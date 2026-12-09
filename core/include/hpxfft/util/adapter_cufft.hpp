#pragma once
#ifndef hpxfft_util_adapter_cufft_H_INCLUDED
#define hpxfft_util_adapter_cufft_H_INCLUDED

#include "cuda_check.hpp"
#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

// cuFFT counterpart of adapter_fftw.hpp. In contrast to the FFTW adapter (one 1D transform per call, run per row by
// HPX tasks) the transforms are batched: one call transforms a whole set of rows or columns on a CUDA stream. The
// plans are asynchronous: execute only enqueues the transform on the stream the plan was made for (or was re-bound to
// with set_stream).
namespace hpxfft::util::cufft_adapter
{
enum class direction { forward = CUFFT_FORWARD, backward = CUFFT_INVERSE };

// A length, batch size, stride or distance of a plan (computed in std::size_t) as the int of the plan API: throws
// std::invalid_argument if it does not fit. `what` names the class for the error message.
inline int plan_int(const std::size_t value, const char *what)
{
    if (value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument(std::string(what)
                                    + ": a length, batch size or stride of a cuFFT plan exceeds INT_MAX ("
                                    + std::to_string(value) + ")");
    }
    return static_cast<int>(value);
}

// Common state: a plan handle, the stream it executes on and the size of the work area it needs. The work area is not
// allocated by cuFFT (auto allocation is off): the owner of the plans allocates one buffer of the largest work_size()
// and hands it to every plan with set_work_area; plans that run on the same stream may share it.
struct plan_base
{
  public:
    plan_base() = default;
    plan_base(const plan_base &) = delete;
    plan_base &operator=(const plan_base &) = delete;
    plan_base(plan_base &&other) noexcept;
    plan_base &operator=(plan_base &&other) noexcept;
    ~plan_base();

    // bytes of work area needed (valid after plan)
    std::size_t work_size() const { return work_size_; }

    // cuFFT work area of work_size() bytes, must stay valid while the plan executes
    void set_work_area(void *work_area);

    bool planned() const { return planned_; }

    // Re-binds the plan to `stream`: the following executes are enqueued there (cufftSetStream). For transforms on a
    // stream of the caller that changes from call to call. Plans that share a work area must not run concurrently on
    // different streams. Throws std::logic_error if the plan is not planned.
    void set_stream(cudaStream_t stream);

    // the stream the next execute is enqueued on (the handle given to plan or set_stream, not owned: invalid once its
    // owner destroys that stream; the library does not use it, for tests and diagnostics)
    cudaStream_t stream() const { return stream_; }

    // estimated floating point operations of one execute (5 N log2 N per complex transform of length N, half for r2c)
    double flops() const { return flops_; }

    void print_plan(FILE *stream) const;

  protected:
    void destroy() noexcept;

    cufftHandle handle_ = 0;
    bool planned_ = false;
    cudaStream_t stream_ = nullptr;
    std::size_t work_size_ = 0;
    double flops_ = 0.0;
    // description for print_plan
    char description_[192] = { 0 };
};

// Batch of `howmany` 1D real-to-complex (double) transforms of `n` real values: transform k reads
// in[k * idist + j * istride] (doubles) and writes out[k * odist + j * ostride] (complex values), j < n / 2 + 1.
// In place on the padded row layout (idist = 2 * odist) works as with FFTW: pass the same pointer.
struct r2c_many : plan_base
{
    void plan(int n, int howmany, int istride, int idist, int ostride, int odist, cudaStream_t stream);

    void execute(double *in, cufftDoubleComplex *out);
};

// One multi-dimensional (rank 1, 2 or 3) real-to-complex (double) transform of an n0 x n1 (x n2) array, in place on the
// padded layout (the last dimension holds 2 * (n / 2 + 1) doubles, like the arrays of the loops): cuFFT's own 2D / 3D
// plan (as cufftPlan2d / cufftPlan3d), which fuses the passes and is faster on one GPU than the separate row and column
// plans. Rank 1 is a single 1D transform. Out of place (out != in) the layout is cuFFT's default one: the input is the
// dense array without padding, the output the dense n0 x n1 x (n / 2 + 1) complex array.
struct r2c_nd : plan_base
{
    void plan(int rank, const int *dims, cudaStream_t stream);

    void execute(double *in, cufftDoubleComplex *out);
};

// Batch of `howmany` 1D complex-to-complex (double) transforms of length `n`: transform k reads in[k * dist + j *
// stride] and writes out[k * dist + j * stride]. With dist = 1 and stride = row length the batch transforms the columns
// of a row-major matrix in place without a transpose (the batch dimension is the contiguous one, so the access
// coalesces). In place (out == in) or out of place (out != in, same layout, the arrays must not overlap; the input is
// left unchanged): the same plan serves both.
struct c2c_many : plan_base
{
    void plan(int n, int howmany, int stride, int dist, direction dir, cudaStream_t stream);

    void execute(cufftDoubleComplex *in, cufftDoubleComplex *out);

  private:
    direction dir_ = direction::forward;
};
}  // namespace hpxfft::util::cufft_adapter
#endif  // hpxfft_util_adapter_cufft_H_INCLUDED

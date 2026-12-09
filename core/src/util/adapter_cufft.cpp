#include "../../include/hpxfft/util/adapter_cufft.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

namespace hpxfft::util::cufft_adapter
{
plan_base::plan_base(plan_base &&other) noexcept :
    handle_(std::exchange(other.handle_, 0)),
    planned_(std::exchange(other.planned_, false)),
    stream_(other.stream_),
    work_size_(std::exchange(other.work_size_, 0)),
    flops_(other.flops_)
{
    std::copy(std::begin(other.description_), std::end(other.description_), std::begin(description_));
}

plan_base &plan_base::operator=(plan_base &&other) noexcept
{
    if (this != &other)
    {
        destroy();
        handle_ = std::exchange(other.handle_, 0);
        planned_ = std::exchange(other.planned_, false);
        stream_ = other.stream_;
        work_size_ = std::exchange(other.work_size_, 0);
        flops_ = other.flops_;
        std::copy(std::begin(other.description_), std::end(other.description_), std::begin(description_));
    }
    return *this;
}

plan_base::~plan_base() { destroy(); }

void plan_base::destroy() noexcept
{
    if (planned_)
    {
        cufftDestroy(handle_);
    }
    handle_ = 0;
    planned_ = false;
    work_size_ = 0;
}

void plan_base::set_work_area(void *work_area) { HPXFFT_CUFFT_CHECK(cufftSetWorkArea(handle_, work_area)); }

void plan_base::set_stream(cudaStream_t stream)
{
    if (!planned_)
    {
        throw std::logic_error("cuFFT plan: set_stream needs a plan");
    }
    HPXFFT_CUFFT_CHECK(cufftSetStream(handle_, stream));
    stream_ = stream;
}

void plan_base::print_plan(FILE *stream) const
{
    std::fprintf(stream, "%s (work area %zu bytes)\n", planned_ ? description_ : "cuFFT plan: not planned", work_size_);
}

void r2c_many::plan(const int n,
                    const int howmany,
                    const int istride,
                    const int idist,
                    const int ostride,
                    const int odist,
                    cudaStream_t stream)
{
    destroy();
    // the embedding of a strided batch: cuFFT only needs it to be at least as large as the access pattern (in
    // long long: the product of a length and a stride may exceed INT_MAX)
    long long ldims[1] = { n };
    long long linembed[1] = { istride > 1 ? static_cast<long long>(n) * istride : n };
    long long lonembed[1] = { ostride > 1 ? static_cast<long long>(n / 2 + 1) * ostride : n / 2 + 1 };
    HPXFFT_CUFFT_CHECK(cufftCreate(&handle_));
    planned_ = true;
    HPXFFT_CUFFT_CHECK(cufftSetAutoAllocation(handle_, 0));
    std::size_t work = 0;
    HPXFFT_CUFFT_CHECK(cufftMakePlanMany64(
        handle_, 1, ldims, linembed, istride, idist, lonembed, ostride, odist, CUFFT_D2Z, howmany, &work));
    work_size_ = work;
    stream_ = stream;
    HPXFFT_CUFFT_CHECK(cufftSetStream(handle_, stream));
    flops_ = 2.5 * n * std::log2(static_cast<double>(n)) * howmany;
    std::snprintf(
        description_,
        sizeof(description_),
        "cuFFT D2Z batch: n=%d howmany=%d istride=%d idist=%d ostride=%d odist=%d",
        n,
        howmany,
        istride,
        idist,
        ostride,
        odist);
}

void r2c_many::execute(double *in, cufftDoubleComplex *out)
{
    HPXFFT_CUFFT_CHECK(cufftExecD2Z(handle_, reinterpret_cast<cufftDoubleReal *>(in), out));
}

void r2c_nd::plan(const int rank, const int *dims, cudaStream_t stream)
{
    if (rank < 1 || rank > 3)
    {
        throw std::invalid_argument("cuFFT r2c_nd plan: rank " + std::to_string(rank) + " is not 1, 2 or 3");
    }
    destroy();
    HPXFFT_CUFFT_CHECK(cufftCreate(&handle_));
    planned_ = true;
    HPXFFT_CUFFT_CHECK(cufftSetAutoAllocation(handle_, 0));
    long long ldims[3] = { dims[0], rank > 1 ? dims[1] : 1, rank > 2 ? dims[2] : 1 };
    std::size_t work = 0;
    // default (packed) layout: an in-place transform then expects the padded last dimension
    HPXFFT_CUFFT_CHECK(cufftMakePlanMany64(handle_, rank, ldims, nullptr, 1, 0, nullptr, 1, 0, CUFFT_D2Z, 1, &work));
    work_size_ = work;
    stream_ = stream;
    HPXFFT_CUFFT_CHECK(cufftSetStream(handle_, stream));
    double points = 1.0;
    for (int i = 0; i < rank; ++i)
    {
        points *= dims[i];
    }
    flops_ = 2.5 * points * std::log2(points);
    std::snprintf(description_,
                  sizeof(description_),
                  "cuFFT D2Z rank %d plan: %d x %d x %d",
                  rank,
                  dims[0],
                  rank > 1 ? dims[1] : 1,
                  rank > 2 ? dims[2] : 1);
}

void r2c_nd::execute(double *in, cufftDoubleComplex *out)
{
    HPXFFT_CUFFT_CHECK(cufftExecD2Z(handle_, reinterpret_cast<cufftDoubleReal *>(in), out));
}

void c2c_many::plan(
    const int n, const int howmany, const int stride, const int dist, const direction dir, cudaStream_t stream)
{
    destroy();
    dir_ = dir;
    HPXFFT_CUFFT_CHECK(cufftCreate(&handle_));
    planned_ = true;
    HPXFFT_CUFFT_CHECK(cufftSetAutoAllocation(handle_, 0));
    std::size_t work = 0;
    long long ldims[1] = { n };
    long long lembed[1] = { static_cast<long long>(n) * stride };
    HPXFFT_CUFFT_CHECK(
        cufftMakePlanMany64(handle_, 1, ldims, lembed, stride, dist, lembed, stride, dist, CUFFT_Z2Z, howmany, &work));
    work_size_ = work;
    stream_ = stream;
    HPXFFT_CUFFT_CHECK(cufftSetStream(handle_, stream));
    flops_ = 5.0 * n * std::log2(static_cast<double>(n)) * howmany;
    std::snprintf(description_,
                  sizeof(description_),
                  "cuFFT Z2Z batch (%s): n=%d howmany=%d stride=%d dist=%d",
                  dir == direction::forward ? "forward" : "backward",
                  n,
                  howmany,
                  stride,
                  dist);
}

void c2c_many::execute(cufftDoubleComplex *in, cufftDoubleComplex *out)
{
    HPXFFT_CUFFT_CHECK(cufftExecZ2Z(handle_, in, out, static_cast<int>(dir_)));
}
}  // namespace hpxfft::util::cufft_adapter

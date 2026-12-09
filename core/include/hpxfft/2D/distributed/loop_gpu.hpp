#pragma once
#ifndef hpxfft_distributed_loop_gpu_H_INCLUDED
#define hpxfft_distributed_loop_gpu_H_INCLUDED

#include "../../util/local_layout.hpp"
#include "../../util/real.hpp"
#include "../../util/transform_guard.hpp"
#include "../../util/vector_2d.hpp"  // for hpxfft::util::vector_2d
#include <cstddef>
#include <hpx/future.hpp>
#include <map>
#include <memory>
#include <string>

// the CUDA stream type (cudaStream_t is CUstream_st *), declared here so that the header needs no CUDA header
struct CUstream_st;

namespace hpxfft::fft2D::distributed
{
// Distributed 2D real-to-complex FFT with one GPU per locality: cuFFT for the 1D transforms (batched), GPU kernels for
// the packing and the transposes, and the exchange between the GPUs through hpx::thrust::device_vector parcels (device
// memory goes straight to the network when HPX has a CUDA-aware parcelport or a device conduit, otherwise HPX stages it
// through pinned host memory). Same data layout and blocks as the CPU class `loop`: every locality holds n_x_local
// rows of 2 * (ny / 2 + 1) doubles; after the transform the y frequencies are split over the localities (the first
// ny / 2 + 1 mod L localities hold one more), or, with set_transposed_output(true), the result stays in the layout
// (y_local, x).
//
// Two ways to use it: the host API (initialize with the data, fft_2d_r2c: host in, host out, one transform per
// initialize) and the device-resident API (initialize with the shape, then any number of fft_2d_r2c_device on a
// device buffer of the caller, see there). The host API is the device-resident transform on an internal buffer with
// the copies around it.
//
// The class lives in a CUDA translation unit (loop_gpu.cu); the header does not include any CUDA or Thrust header.
struct loop_gpu
{
  public:
    using vector_2d = hpxfft::util::vector_2d<real>;

    loop_gpu();
    ~loop_gpu();
    loop_gpu(loop_gpu &&) noexcept;
    loop_gpu &operator=(loop_gpu &&) noexcept;
    loop_gpu(const loop_gpu &) = delete;
    loop_gpu &operator=(const loop_gpu &) = delete;

    // COMM_FLAG: "p2p" (every locality sends one block to each other locality over a channel communicator and
    // unpacks the blocks as they arrive) or "all_to_all" (hpx::collectives::all_to_all with device rows, needs at least
    // three localities) or "mailbox" (like p2p, but the rows are deposited by a plain action in a mailbox of the destination:
    // HPX does not copy the received row, which the channel communicator of p2p does). PLAN_FLAG is accepted for parity with the CPU classes. ny: real values per row, 0 derives it
    // from the row length. device: CUDA device of this locality (-1: SLURM_LOCALID modulo the number of visible
    // devices, or the current device). Collective: call it on every locality.
    void initialize(vector_2d values_vec,
                    const std::string COMM_FLAG,
                    const std::string PLAN_FLAG,
                    const std::size_t ny = 0,
                    const int device = -1);

    // Shape-only initialize for the device-resident API: the global size nx x ny (real values), nx divisible by the
    // number of localities; the flags and the device as above. Makes the plans, the scratch buffer (layout() has the
    // sizes) and the exchange, no buffer for the data. Collective.
    void initialize(std::size_t nx, std::size_t ny, std::string COMM_FLAG, std::string PLAN_FLAG, int device = -1);

    // Host in, host out: one transform per initialize (std::logic_error otherwise). Collective.
    vector_2d fft_2d_r2c();

    // The block of this locality in the buffer of fft_2d_r2c_device, for the current set_transposed_output; valid after
    // either initialize. Input: n_x_local rows of 2 * (ny / 2 + 1) doubles; output: n_x_local x (ny / 2 + 1) complex
    // values (the x rows of this locality, like the host API) or, transposed, local_y_count() x nx complex values (the
    // y frequencies of this locality, like cuFFTMp's Y-slab layout). buffer_doubles is the capacity the buffer needs.
    hpxfft::util::local_layout layout() const;

    // Device-resident forward transform in place on `data`: device memory of the caller on the device of this object
    // (cudaMalloc / cudaMallocAsync; managed or host memory, or memory of another device: std::invalid_argument), 16
    // byte aligned, with room for capacity_doubles >= layout().buffer_doubles doubles (std::invalid_argument
    // otherwise), holding the input block of layout(); the result replaces it (layout()). `stream`: the CUDA stream of
    // the caller (nullptr: the internal stream of the object, not the legacy default stream; cudaStreamPerThread:
    // std::invalid_argument). The transform is
    // ordered after the work already queued on `stream`, and work queued on `stream` after the call is ordered after
    // the transform. Collective (every locality calls it, on an HPX thread, with the same transposed setting): it
    // suspends in the exchanges and returns once all its work is queued; the future is ready when the stream has
    // passed the end of the transform. The caller keeps the buffer alive (and does not touch it from other streams)
    // until then. Any number of transforms per initialize, one at a time per object (a call or an initialize while
    // a transform of the same object runs: std::logic_error, on this locality only). If a transform throws, the contents of the
    // buffer are undefined and the object is unusable until the next initialize (std::logic_error). The rejection of
    // the buffer or the stream is per locality: with the mailbox exchange it fails the transform (the peers are told,
    // the object needs a new initialize), with p2p and all_to_all the object stays usable and the peers wait (see
    // hpxfft/util/device_api.hpp, device_transform). get_measurement is not updated.
    hpx::future<void> fft_2d_r2c_device(double *data, std::size_t capacity_doubles, CUstream_st *stream = nullptr);

    // Skip the final transpose: the result stays in the layout (y_local, x) and the second exchange is not needed.
    void set_transposed_output(bool transposed_out) { transposed_out_ = transposed_out; }

    // Benchmarking aid (call before initialize): after the upload of the input every locality waits in a barrier before the transform
    // starts, so that the exchange does not include the wait for localities whose upload was slower (host memory contention makes
    // the uploads of many ranks of a node finish at very different times). The wait is reported as the measurement "sync"
    // (included in "total"): the transform without the copies is total - h2d - d2h - sync.
    void set_synchronize_after_upload(bool synchronize) { synchronize_after_upload_ = synchronize; }

    // Timings of the last host API transform (fft_2d_r2c). keys: plan, plan_flops, h2d, first_fftw, first_split (packing), first_comm (exchange and unpacking),
    // first_trans (always 0: the unpacking transposes during the exchange), second_fftw, second_split, second_comm,
    // second_trans (0), d2h, total
    real get_measurement(const std::string &name) const;

    // y frequencies held by this locality in the transposed output, and the first one; valid after either initialize
    std::size_t local_y_count() const;
    std::size_t local_y_offset() const;

  private:
    vector_2d host_transform();

    struct impl;
    std::unique_ptr<impl> impl_;
    bool transposed_out_ = false;
    bool synchronize_after_upload_ = false;
};
}  // namespace hpxfft::fft2D::distributed
#endif  // hpxfft_distributed_loop_gpu_H_INCLUDED

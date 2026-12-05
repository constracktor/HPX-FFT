#pragma once
#ifndef hpxfft_distributed_loop_gpu_H_INCLUDED
#define hpxfft_distributed_loop_gpu_H_INCLUDED

#include "../../util/real.hpp"
#include "../../util/transform_guard.hpp"
#include "../../util/vector_2d.hpp"  // for hpxfft::util::vector_2d
#include <cstddef>
#include <map>
#include <memory>
#include <string>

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

    // Host in, host out: one transform per initialize (std::logic_error otherwise). Collective.
    vector_2d fft_2d_r2c();

    // Skip the final transpose: the result stays in the layout (y_local, x) and the second exchange is not needed.
    void set_transposed_output(bool transposed_out) { transposed_out_ = transposed_out; }

    // Benchmarking aid (call before initialize): after the upload of the input every locality waits in a barrier before the transform
    // starts, so that the exchange does not include the wait for localities whose upload was slower (host memory contention makes
    // the uploads of many ranks of a node finish at very different times). The wait is reported as the measurement "sync"
    // (included in "total"): the transform without the copies is total - h2d - d2h - sync.
    void set_synchronize_after_upload(bool synchronize) { synchronize_after_upload_ = synchronize; }

    // keys: plan, plan_flops, h2d, first_fftw, first_split (packing), first_comm (exchange and unpacking),
    // first_trans (always 0: the unpacking transposes during the exchange), second_fftw, second_split, second_comm,
    // second_trans (0), d2h, total
    real get_measurement(const std::string &name) const;

    // y frequencies held by this locality in the transposed output, and the first one; valid after initialize
    std::size_t local_y_count() const;
    std::size_t local_y_offset() const;

  private:
    struct impl;
    std::unique_ptr<impl> impl_;
    bool transposed_out_ = false;
    bool synchronize_after_upload_ = false;
};
}  // namespace hpxfft::fft2D::distributed
#endif  // hpxfft_distributed_loop_gpu_H_INCLUDED

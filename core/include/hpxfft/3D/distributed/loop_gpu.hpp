#pragma once
#ifndef hpxfft_distributed_loop_gpu_3D_H_INCLUDED
#define hpxfft_distributed_loop_gpu_3D_H_INCLUDED

#include "../../util/real.hpp"
#include "../../util/transform_guard.hpp"
#include "../../util/vector_3d.hpp"  // for hpxfft::util::vector_3d
#include <cstddef>
#include <map>
#include <memory>
#include <string>

namespace hpxfft::fft3D::distributed
{
// Distributed 3D real-to-complex FFT with slab decomposition and one GPU per locality: x is distributed, every
// locality holds n_x_local x ny x 2 * (nz / 2 + 1) doubles (the layout of the CPU class loop::slab). cuFFT does the
// transforms in z (batched rows), y (strided, one execution per x plane) and x (contiguous after the exchange); the
// GPUs exchange blocks of y as hpx::thrust::device_vector rows. The result is x-distributed like the input, or with
// set_transposed_output(true) in the layout (y_local, z, x) with y distributed (blocks of ny / L rows, the first ny % L
// localities hold one more), like the CPU class. Lives in a CUDA translation unit (slab_gpu.cu); this header includes
// no CUDA or Thrust header.
struct slab_gpu
{
  public:
    using vector_3d = hpxfft::util::vector_3d<real>;

    slab_gpu();
    ~slab_gpu();
    slab_gpu(slab_gpu &&) noexcept;
    slab_gpu &operator=(slab_gpu &&) noexcept;
    slab_gpu(const slab_gpu &) = delete;
    slab_gpu &operator=(const slab_gpu &) = delete;

    // COMM_FLAG: "p2p" (default exchange: per-peer channel communicator, blocks are unpacked as they arrive) or
    // "all_to_all" (hpx::collectives::all_to_all with device rows, at least three localities) or "mailbox" (like p2p, but a plain action deposits the rows in a mailbox of the destination: HPX does not copy the received row, as the channel communicator of p2p does). nz: real values per row
    // in z, 0 derives it from the row length. device: CUDA device (-1: SLURM_LOCALID modulo the visible devices, or the
    // current one; give each locality exactly one visible GPU). Collective.
    void initialize(vector_3d values_vec,
                    const std::string COMM_FLAG,
                    const std::string PLAN_FLAG,
                    const std::size_t nz = 0,
                    const int device = -1);

    // Host in, host out; one transform per initialize (std::logic_error otherwise). Collective.
    vector_3d fft_3d_r2c();

    // Skip the final exchange: the result stays in the layout (y_local, z, x). Call it before initialize.
    void set_transposed_output(bool transposed_out) { transposed_out_ = transposed_out; }

    // Benchmarking aid (call before initialize): after the upload of the input every locality waits in a barrier before the transform
    // starts, so that the exchange does not include the wait for localities whose upload was slower (host memory contention makes
    // the uploads of many ranks of a node finish at very different times). The wait is reported as the measurement "sync"
    // (included in "total"): the transform without the copies is total - h2d - d2h - sync.
    void set_synchronize_after_upload(bool synchronize) { synchronize_after_upload_ = synchronize; }

    // keys: plan, plan_flops, h2d, first_fftw (z), second_fftw (y), first_split (packing), first_comm (exchange and
    // unpacking), third_fftw (x), second_split, second_comm, d2h, total
    real get_measurement(const std::string &name) const;

    // y rows held by this locality in the transposed output, and the first one; valid after initialize
    std::size_t local_y_count() const;
    std::size_t local_y_offset() const;

  private:
    struct impl;
    std::unique_ptr<impl> impl_;
    bool transposed_out_ = false;
    bool synchronize_after_upload_ = false;
};

// Distributed 3D real-to-complex FFT with pencil decomposition and one GPU per locality: the P = q * q localities form
// a q x q grid (position (me / q, me % q) in x and y), every locality holds n_x_local x n_y_local x 2 * (nz / 2 + 1)
// doubles (the layout of the CPU class loop::pencil). cuFFT does the batched transforms in z, y and x, and the GPUs
// exchange blocks as hpx::thrust::device_vector rows within the two groups of q localities (same x position, same y
// position). The result is in the input layout, or with set_transposed_output(true) in (y_local, z_local, x) with y
// offset pos_x * n_y_local and z offset local_z_offset(), like the CPU class. Lives in a CUDA translation unit
// (pencil_gpu.cu).
struct pencil_gpu
{
  public:
    using vector_3d = hpxfft::util::vector_3d<real>;

    pencil_gpu();
    ~pencil_gpu();
    pencil_gpu(pencil_gpu &&) noexcept;
    pencil_gpu &operator=(pencil_gpu &&) noexcept;
    pencil_gpu(const pencil_gpu &) = delete;
    pencil_gpu &operator=(const pencil_gpu &) = delete;

    // COMM_FLAG: "p2p" or "all_to_all" (the latter only for q >= 3, i.e. 9 or more localities). The number of
    // localities must be a square number. Collective.
    void initialize(vector_3d values_vec,
                    const std::string COMM_FLAG,
                    const std::string PLAN_FLAG,
                    const std::size_t nz = 0,
                    const int device = -1);

    // Host in, host out; one transform per initialize. Collective.
    vector_3d fft_3d_r2c();

    // Skip the two exchanges back to the original layout. Call it before initialize.
    void set_transposed_output(bool transposed_out) { transposed_out_ = transposed_out; }

    // Benchmarking aid (call before initialize): after the upload of the input every locality waits in a barrier before the transform
    // starts, so that the exchange does not include the wait for localities whose upload was slower (host memory contention makes
    // the uploads of many ranks of a node finish at very different times). The wait is reported as the measurement "sync"
    // (included in "total"): the transform without the copies is total - h2d - d2h - sync.
    void set_synchronize_after_upload(bool synchronize) { synchronize_after_upload_ = synchronize; }

    // keys: plan, plan_flops, h2d, first_fftw (z), first_comm, second_fftw (y), second_comm, third_fftw (x),
    // third_comm, fourth_comm (the two exchanges back, 0 with transposed output), d2h, total
    real get_measurement(const std::string &name) const;

    // blocks of the transposed output (y_local, z_local, x): valid after initialize
    std::size_t local_z_count() const;
    std::size_t local_z_offset() const;
    std::size_t local_y_count() const;
    std::size_t local_y_offset() const;

  private:
    struct impl;
    std::unique_ptr<impl> impl_;
    bool transposed_out_ = false;
    bool synchronize_after_upload_ = false;
};
}  // namespace hpxfft::fft3D::distributed
#endif  // hpxfft_distributed_loop_gpu_3D_H_INCLUDED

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
    // "all_to_all" (hpx::collectives::all_to_all with device rows, at least three localities). nz: real values per row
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
};
}  // namespace hpxfft::fft3D::distributed
#endif  // hpxfft_distributed_loop_gpu_3D_H_INCLUDED

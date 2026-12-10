#pragma once
#ifndef hpxfft_distributed_loop_gpu_3D_H_INCLUDED
#define hpxfft_distributed_loop_gpu_3D_H_INCLUDED

#include "../../util/local_layout.hpp"
#include "../../util/real.hpp"
#include "../../util/transform_guard.hpp"
#include "../../util/vector_3d.hpp"  // for hpxfft::util::vector_3d
#include <cstddef>
#include <hpx/future.hpp>
#include <map>
#include <memory>
#include <string>

// the CUDA stream type (cudaStream_t is CUstream_st *), declared here so that the header needs no CUDA header
struct CUstream_st;

namespace hpxfft::fft3D::distributed
{
// Distributed 3D real-to-complex FFT with slab decomposition and one GPU per locality: x is distributed, every locality
// holds n_x_local x ny x 2 * (nz / 2 + 1) doubles (the layout of the CPU class loop::slab). cuFFT does the transforms in
// z, y and x, and the GPUs exchange blocks of y as hpx::thrust::device_vector rows. The result is x-distributed like
// the input, or with set_transposed_output(true) in the layout (y_local, z, x) with y distributed, like the CPU class.
// Lives in a CUDA translation unit (slab_gpu.cu); this header includes no CUDA or Thrust header.
//
// Host API: initialize with the data, fft_3d_r2c (host in, host out, one transform per initialize).
// Device-resident API: initialize with the shape, then any number of fft_3d_r2c_device on a device buffer of the caller.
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

    // Shape-only initialize for the device-resident API: the global size nx x ny x nz (real values), nx divisible by
    // the number of localities, ny at least the number of localities; the flags and the device as above. Makes the
    // plans, the scratch buffer (n_y_local x (nz / 2 + 1) x nx complex values) and the exchange, no buffer for the
    // data. Collective.
    void initialize(std::size_t nx,
                    std::size_t ny,
                    std::size_t nz,
                    std::string COMM_FLAG,
                    std::string PLAN_FLAG,
                    int device = -1);

    // Host in, host out; one transform per initialize (std::logic_error otherwise). Collective.
    vector_3d fft_3d_r2c();

    // The block of this locality in the buffer of fft_3d_r2c_device for the current set_transposed_output; valid after
    // either initialize. Input: the x slab, n_x_local x ny padded rows of 2 * (nz / 2 + 1) doubles, offsets (x0, 0).
    // Output: n_x_local x ny x (nz / 2 + 1) complex values (x, y, z), offsets (x0, 0, 0); or, transposed,
    // local_y_count() x (nz / 2 + 1) x nx complex values (y_local, z, x), offsets (local_y_offset(), 0, 0). buffer_doubles is the capacity the buffer needs.
    hpxfft::util::local_layout layout() const;

    // Device-resident forward transform in place on `data`: a device buffer of the caller on the device of this object,
    // 16 byte aligned, with room for capacity_doubles >= layout().buffer_doubles doubles, holding the input block of
    // layout(); the result replaces it (std::invalid_argument for other memory, a too small buffer or
    // cudaStreamPerThread). `stream`: the stream of the caller (nullptr: the internal stream of the object); the
    // transform is ordered with the work queued on it.
    // Collective: every locality calls it on an HPX thread with the same transposed setting. The future is ready when
    // the stream has passed the end of the transform; the caller keeps the buffer alive until then.
    // One transform at a time per object (std::logic_error otherwise). If a transform throws, the object needs a new
    // initialize. A rejected buffer or stream fails the transform with the mailbox exchange (the peers are told), with
    // p2p and all_to_all the peers wait (see hpxfft/util/device_api.hpp). get_measurement is not updated.
    hpx::future<void> fft_3d_r2c_device(double *data, std::size_t capacity_doubles, CUstream_st *stream = nullptr);

    // Skip the final exchange: the result stays in the layout (y_local, z, x). Host API: call it before initialize.
    // Device-resident API: every fft_3d_r2c_device uses the current setting (layout() describes it).
    void set_transposed_output(bool transposed_out) { transposed_out_ = transposed_out; }

    // Benchmarking aid (call before initialize): after the upload of the input every locality waits in a barrier before the transform
    // starts, so that the exchange does not include the wait for localities whose upload was slower (host memory contention makes
    // the uploads of many ranks of a node finish at very different times). The wait is reported as the measurement "sync"
    // (included in "total"): the transform without the copies is total - h2d - d2h - sync.
    void set_synchronize_after_upload(bool synchronize) { synchronize_after_upload_ = synchronize; }

    // Timings of the last host API transform (fft_3d_r2c). keys: plan, plan_flops, h2d, first_fftw (z), second_fftw
    // (y), first_split (packing), first_comm (exchange and unpacking), third_fftw (x), second_split, second_comm, d2h,
    // total
    real get_measurement(const std::string &name) const;

    // y rows held by this locality in the transposed output, and the first one; valid after either initialize
    std::size_t local_y_count() const;
    std::size_t local_y_offset() const;

  private:
    vector_3d host_transform();

    struct impl;
    std::unique_ptr<impl> impl_;
    bool transposed_out_ = false;
    bool synchronize_after_upload_ = false;
};

// Distributed 3D real-to-complex FFT with pencil decomposition and one GPU per locality: the P = q * q localities form a
// q x q grid (position (me / q, me % q) in x and y), every locality holds n_x_local x n_y_local x 2 * (nz / 2 + 1)
// doubles (the layout of the CPU class loop::pencil). cuFFT does the batched transforms in z, y and x, and the GPUs
// exchange blocks as hpx::thrust::device_vector rows within the two groups of q localities. The result is in the input
// layout, or with set_transposed_output(true) in (y_local, z_local, x), like the CPU class.
// Lives in a CUDA translation unit (pencil_gpu.cu). Host API and device-resident API as for slab_gpu.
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

    // COMM_FLAG: "p2p", "mailbox" or "all_to_all" (the latter only for q >= 3, i.e. 9 or more localities); see
    // slab_gpu. The number of
    // localities must be a square number. Collective.
    void initialize(vector_3d values_vec,
                    const std::string COMM_FLAG,
                    const std::string PLAN_FLAG,
                    const std::size_t nz = 0,
                    const int device = -1);

    // Shape-only initialize for the device-resident API: the global size nx x ny x nz (real values) on P = q * q
    // localities, nx and ny divisible by q, nz / 2 + 1 at least q; the flags and the device as above. Makes the plans,
    // the scratch buffer (n_x_local x local_z_count() x ny complex values) and the two exchanges, no buffer for the
    // data. Collective.
    void initialize(std::size_t nx,
                    std::size_t ny,
                    std::size_t nz,
                    std::string COMM_FLAG,
                    std::string PLAN_FLAG,
                    int device = -1);

    // Host in, host out; one transform per initialize. Collective.
    vector_3d fft_3d_r2c();

    // The block of this locality in the buffer of fft_3d_r2c_device for the current set_transposed_output; valid after
    // either initialize. Input: the pencil, n_x_local x n_y_local padded rows of 2 * (nz / 2 + 1) doubles, offsets
    // (pos_x * n_x_local, pos_y * n_y_local). Output: n_x_local x n_y_local x (nz / 2 + 1) complex values (x, y, z) with
    // the offsets of the input; or, transposed, n_y_local x local_z_count() x nx complex values (y_local, z_local, x),
    // offsets (local_y_offset(), local_z_offset(), 0). buffer_doubles: the larger of the input and the x pencils, which
    // pass through the buffer also for the natural output.
    hpxfft::util::local_layout layout() const;

    // Device-resident forward transform in place on `data`: the contract of slab_gpu::fft_3d_r2c_device (device
    // memory of the object's device, 16 byte aligned, capacity_doubles >= layout().buffer_doubles, holding the input
    // block of layout(); the result replaces it; nullptr stream: the internal stream; collective, one transform at a
    // time per object, any number per initialize; after a failure initialize again; get_measurement is not updated).
    hpx::future<void> fft_3d_r2c_device(double *data, std::size_t capacity_doubles, CUstream_st *stream = nullptr);

    // Skip the two exchanges back to the original layout. Host API: call it before initialize. Device-resident API:
    // every fft_3d_r2c_device uses the current setting (layout() describes it).
    void set_transposed_output(bool transposed_out) { transposed_out_ = transposed_out; }

    // Benchmarking aid (call before initialize): after the upload of the input every locality waits in a barrier before the transform
    // starts, so that the exchange does not include the wait for localities whose upload was slower (host memory contention makes
    // the uploads of many ranks of a node finish at very different times). The wait is reported as the measurement "sync"
    // (included in "total"): the transform without the copies is total - h2d - d2h - sync.
    void set_synchronize_after_upload(bool synchronize) { synchronize_after_upload_ = synchronize; }

    // Timings of the last host API transform (fft_3d_r2c). keys: plan, plan_flops, h2d, first_fftw (z), first_comm, second_fftw (y), second_comm, third_fftw (x),
    // third_comm, fourth_comm (the two exchanges back, 0 with transposed output), d2h, total
    real get_measurement(const std::string &name) const;

    // blocks of the transposed output (y_local, z_local, x): valid after either initialize
    std::size_t local_z_count() const;
    std::size_t local_z_offset() const;
    std::size_t local_y_count() const;
    std::size_t local_y_offset() const;

  private:
    vector_3d host_transform();

    struct impl;
    std::unique_ptr<impl> impl_;
    bool transposed_out_ = false;
    bool synchronize_after_upload_ = false;
};
}  // namespace hpxfft::fft3D::distributed
#endif  // hpxfft_distributed_loop_gpu_3D_H_INCLUDED

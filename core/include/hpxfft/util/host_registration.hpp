#pragma once
#ifndef hpxfft_util_host_registration_H_INCLUDED
#define hpxfft_util_host_registration_H_INCLUDED

#include <cstddef>
#include <cuda_runtime.h>

namespace hpxfft::util
{
// Page-locks a host buffer (the vector_2d / vector_3d of a GPU class, allocated with new T[]) for the copies of one
// transform and unlocks it when it leaves its scope, also by an exception (after the work queued on `stream`, which
// may still copy from or to the buffer: declare it after the buffer, so that it is destroyed first). A copy from or to
// pageable memory blocks the calling worker thread until it is done and runs at about half the bandwidth; a registered
// buffer is copied by the DMA engine while the thread waits on a future (spike/pinned_copy.cu: 512 MiB on an A100
// PCIe, H2D 48 -> 27 ms, D2H 55 -> 27 ms, the registration and unregistration take 17 ms). If the registration fails
// (or the buffer is already registered by the caller) the copies just stay pageable. Portable: whatever device is
// current on the worker thread.
class host_registration
{
  public:
    host_registration(void *data, const std::size_t bytes, cudaStream_t stream) noexcept :
        stream_(stream)
    {
        if (data != nullptr && bytes > 0)
        {
            if (cudaHostRegister(data, bytes, cudaHostRegisterPortable) == cudaSuccess)
            {
                data_ = data;
            }
            else
            {
                // not sticky: clear it, the copies stay pageable
                (void) cudaGetLastError();
            }
        }
    }

    host_registration(const host_registration &) = delete;
    host_registration &operator=(const host_registration &) = delete;

    ~host_registration()
    {
        if (data_ != nullptr)
        {
            cudaStreamSynchronize(stream_);
            cudaHostUnregister(data_);
        }
    }

    bool registered() const noexcept { return data_ != nullptr; }

  private:
    void *data_ = nullptr;
    cudaStream_t stream_;
};
}  // namespace hpxfft::util
#endif  // hpxfft_util_host_registration_H_INCLUDED

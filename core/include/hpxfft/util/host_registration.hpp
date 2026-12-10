#pragma once
#ifndef hpxfft_util_host_registration_H_INCLUDED
#define hpxfft_util_host_registration_H_INCLUDED

#include <cstddef>
#include <cuda_runtime.h>

namespace hpxfft::util
{
// Page-locks a host buffer (the vector_2d / vector_3d of a GPU class) for the copies of one transform and unlocks it
// when it leaves its scope, also by an exception (after the work queued on `stream`: declare it after the buffer, so
// that it is destroyed first). Copies from or to pageable memory block the worker thread and run at about half the
// bandwidth. If the registration fails (or the buffer is already registered) the copies just stay pageable.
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

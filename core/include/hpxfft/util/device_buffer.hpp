#pragma once
#ifndef hpxfft_util_device_buffer_H_INCLUDED
#define hpxfft_util_device_buffer_H_INCLUDED

#include "cuda_check.hpp"
#include <cstddef>
#include <cstdio>
#include <utility>

namespace hpxfft::util
{
// Owning device allocation of `n` elements of T, stream-ordered (cudaMallocAsync / cudaFreeAsync on the stream it was
// created with). Move-only; a moved-from buffer is empty. A failed free (the destructor cannot throw) falls back to a
// plain cudaFree and is reported on stderr if that fails too.
template <typename T>
class device_buffer
{
  public:
    device_buffer() = default;

    device_buffer(const std::size_t n, cudaStream_t stream) :
        size_(n),
        stream_(stream)
    {
        if (n > 0)
        {
            HPXFFT_CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void **>(&ptr_), n * sizeof(T), stream));
        }
    }

    device_buffer(const device_buffer &) = delete;
    device_buffer &operator=(const device_buffer &) = delete;

    device_buffer(device_buffer &&o) noexcept :
        ptr_(std::exchange(o.ptr_, nullptr)),
        size_(std::exchange(o.size_, 0)),
        stream_(o.stream_)
    { }

    device_buffer &operator=(device_buffer &&o) noexcept
    {
        if (this != &o)
        {
            release();
            ptr_ = std::exchange(o.ptr_, nullptr);
            size_ = std::exchange(o.size_, 0);
            stream_ = o.stream_;
        }
        return *this;
    }

    ~device_buffer() { release(); }

    T *data() noexcept { return ptr_; }

    const T *data() const noexcept { return ptr_; }

    std::size_t size() const noexcept { return size_; }

    std::size_t bytes() const noexcept { return size_ * sizeof(T); }

    cudaStream_t stream() const noexcept { return stream_; }

  private:
    void release() noexcept
    {
        if (ptr_ != nullptr)
        {
            cudaError_t e = cudaFreeAsync(ptr_, stream_);
            if (e != cudaSuccess)
            {
                // clear the error state, then free without the stream (e.g. a stream that is no longer valid)
                cudaGetLastError();
                e = cudaFree(ptr_);
            }
            if (e != cudaSuccess && e != cudaErrorCudartUnloading)
            {
                // a destructor cannot throw: report it (at process exit, after the runtime is gone, stay quiet)
                cudaGetLastError();
                std::fprintf(stderr,
                             "hpxfft::util::device_buffer: freeing %zu bytes failed: %s\n",
                             bytes(),
                             cudaGetErrorString(e));
            }
            ptr_ = nullptr;
        }
        size_ = 0;
    }

    T *ptr_ = nullptr;
    std::size_t size_ = 0;
    cudaStream_t stream_ = nullptr;
};
}  // namespace hpxfft::util
#endif  // hpxfft_util_device_buffer_H_INCLUDED

#pragma once
#ifndef hpxfft_util_device_buffer_H_INCLUDED
#define hpxfft_util_device_buffer_H_INCLUDED

#include "cuda_check.hpp"
#include <cstddef>
#include <utility>

namespace hpxfft::util
{
// Owning device allocation of `n` elements of T, stream-ordered (cudaMallocAsync / cudaFreeAsync on the stream it was
// created with). Move-only; a moved-from buffer is empty.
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
            cudaFreeAsync(ptr_, stream_);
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

#pragma once
#ifndef hpxfft_util_device_vector_2d_H_INCLUDED
#define hpxfft_util_device_vector_2d_H_INCLUDED

#include "device_buffer.hpp"
#include "vector_2d.hpp"
#include <cstddef>

namespace hpxfft::util
{
// Row-major matrix in device memory (the device counterpart of vector_2d, same layout). Move-only. Copies to and from
// vector_2d are stream-ordered; the host memory must stay valid until the stream has passed them (synchronize, or wait
// for the event future the caller took).
template <typename T>
class device_vector_2d
{
  public:
    device_vector_2d() = default;

    device_vector_2d(const std::size_t n_row, const std::size_t n_col, cudaStream_t stream) :
        buffer_(n_row * n_col, stream),
        n_row_(n_row),
        n_col_(n_col)
    { }

    // device copy of a host matrix
    static device_vector_2d from_host(const vector_2d<T> &host, cudaStream_t stream)
    {
        device_vector_2d result(host.n_row(), host.n_col(), stream);
        if (host.size() > 0)
        {
            HPXFFT_CUDA_CHECK(
                cudaMemcpyAsync(result.data(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
        }
        return result;
    }

    // asynchronous copy into the (same shaped) host matrix
    void to_host(vector_2d<T> &host, cudaStream_t stream) const
    {
        if (host.n_row() != n_row_ || host.n_col() != n_col_)
        {
            host = vector_2d<T>(n_row_, n_col_, vector_2d<T>::uninitialized);
        }
        if (size() > 0)
        {
            HPXFFT_CUDA_CHECK(cudaMemcpyAsync(host.data(), data(), size() * sizeof(T), cudaMemcpyDeviceToHost, stream));
        }
    }

    T *data() noexcept { return buffer_.data(); }

    const T *data() const noexcept { return buffer_.data(); }

    T *row(const std::size_t i) noexcept { return buffer_.data() + i * n_col_; }

    std::size_t n_row() const noexcept { return n_row_; }

    std::size_t n_col() const noexcept { return n_col_; }

    std::size_t size() const noexcept { return n_row_ * n_col_; }

  private:
    device_buffer<T> buffer_;
    std::size_t n_row_ = 0;
    std::size_t n_col_ = 0;
};
}  // namespace hpxfft::util
#endif  // hpxfft_util_device_vector_2d_H_INCLUDED

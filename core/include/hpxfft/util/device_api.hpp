#pragma once
#ifndef hpxfft_util_device_api_H_INCLUDED
#define hpxfft_util_device_api_H_INCLUDED

// Shared pieces of the device-resident API of the distributed GPU classes (fft_*_device): one transform at a time per
// object, and the checks of the state of the object and of the arguments of a call. For CUDA translation units.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace hpxfft::util
{
// One transform at a time per object: std::logic_error if another one of the same object runs.
class busy_guard
{
  public:
    busy_guard(std::atomic<bool> &busy, const std::string &what) :
        busy_(busy)
    {
        if (busy_.exchange(true))
        {
            throw std::logic_error(what + ": another transform of this object is running");
        }
    }

    busy_guard(const busy_guard &) = delete;
    busy_guard &operator=(const busy_guard &) = delete;

    ~busy_guard() { busy_.store(false); }

  private:
    std::atomic<bool> &busy_;
};

// std::logic_error unless the object has the shape, plans and exchange (initialized) and no transform of it failed
// since (broken).
inline void check_device_state(const bool initialized, const bool broken, const std::string &what)
{
    if (!initialized)
    {
        throw std::logic_error(what + " needs a successful initialize: call initialize first");
    }
    if (broken)
    {
        throw std::logic_error(what + ": a previous transform failed, initialize again");
    }
}

// The checks of the arguments of a device-resident transform, before any communication (std::invalid_argument): the
// buffer is plain device memory on `device` (not managed, not host memory, not memory of another device), 16 byte
// aligned (double2) and holds at least `needed` doubles; the stream (if not nullptr) belongs to `device` (checked with
// CUDA 12.8 or newer). Returns the stream to run on: `stream`, or `internal` for nullptr.
inline cudaStream_t check_device_arguments(const double *data,
                                           const std::size_t capacity_doubles,
                                           const std::size_t needed,
                                           const int device,
                                           cudaStream_t stream,
                                           cudaStream_t internal,
                                           const std::string &what)
{
    if (data == nullptr)
    {
        throw std::invalid_argument(what + ": the buffer is a null pointer");
    }
    if (reinterpret_cast<std::uintptr_t>(data) % alignof(double2) != 0)
    {
        throw std::invalid_argument(what + ": the buffer is not 16 byte aligned (double2)");
    }
    if (capacity_doubles < needed)
    {
        throw std::invalid_argument(what + ": the capacity of the buffer (" + std::to_string(capacity_doubles)
                                    + " doubles) is smaller than layout().buffer_doubles (" + std::to_string(needed)
                                    + ")");
    }
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, data) != cudaSuccess)
    {
        (void) cudaGetLastError();
        throw std::invalid_argument(what + ": the buffer is not memory known to CUDA");
    }
    if (attr.type == cudaMemoryTypeManaged)
    {
        throw std::invalid_argument(what + ": the buffer is managed memory (plain device memory needed)");
    }
    if (attr.type != cudaMemoryTypeDevice)
    {
        throw std::invalid_argument(what + ": the buffer is not device memory");
    }
    if (attr.device != device)
    {
        throw std::invalid_argument(what + ": the buffer is on device " + std::to_string(attr.device)
                                    + ", the transform runs on device " + std::to_string(device));
    }
    if (stream == nullptr)
    {
        return internal;
    }
#if CUDART_VERSION >= 12080
    int stream_device = -1;
    if (cudaStreamGetDevice(stream, &stream_device) != cudaSuccess || stream_device != device)
    {
        (void) cudaGetLastError();
        throw std::invalid_argument(what + ": the stream does not belong to device " + std::to_string(device));
    }
#endif
    return stream;
}
}  // namespace hpxfft::util
#endif  // hpxfft_util_device_api_H_INCLUDED

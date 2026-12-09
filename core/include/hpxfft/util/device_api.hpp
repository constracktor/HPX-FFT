#pragma once
#ifndef hpxfft_util_device_api_H_INCLUDED
#define hpxfft_util_device_api_H_INCLUDED

// Shared pieces of the distributed GPU classes: one transform at a time per object, the checks of the arguments of a
// device-resident call, and the entries of the device-resident (fft_*_device) and host API transforms with their
// handling of rejections and failures. For CUDA translation units (device_exchange.hpp).
#include "cuda_check.hpp"
#include "cuda_polling.hpp"
#include "device_exchange.hpp"
#include "transform_guard.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>

namespace hpxfft::util
{
// One transform at a time per object, and no initialize while one runs: std::logic_error if another call of the same
// object holds the guard.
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

// The checks of the arguments of a device-resident transform, before any communication (std::invalid_argument): the
// buffer is plain device memory on `device` (not managed, not host memory, not memory of another device), 16 byte
// aligned (double2) and holds at least `needed` doubles; the stream (if not nullptr) is not cudaStreamPerThread and
// belongs to `device` (checked with CUDA 12.8 or newer). Returns the stream to run on: `stream`, or `internal` for
// nullptr.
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
    if (stream == cudaStreamPerThread)
    {
        // the per-thread default stream of the calling OS thread: the call suspends in the exchanges and may resume on
        // another worker thread, whose per-thread stream is another one (no ordering with the work of the caller)
        throw std::invalid_argument(what
                                    + ": cudaStreamPerThread is not supported (the call may resume on another OS "
                                      "thread): pass a stream created with cudaStreamCreate, or nullptr");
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

// the exchanges of an object (one; two for the pencil)
using exchange_list = std::initializer_list<device_exchange *>;

// in a handler of the exception that ends a transform: fail() of every exchange (markers to the peers of the mailbox
// exchange)
inline void fail_exchanges(const exchange_list exchanges) noexcept
{
    for (device_exchange *ex : exchanges)
    {
        ex->fail();
    }
}

// std::logic_error for a call on an object whose previous transform failed; the exchanges fail (again: the markers
// went out with the failure, unless it happened where they could not be sent) so that peers do not wait for it
[[noreturn]] inline void reject_broken(const exchange_list exchanges, const std::string &what)
{
    try
    {
        throw std::logic_error(what + ": a previous transform failed, initialize again");
    }
    catch (...)
    {
        fail_exchanges(exchanges);
        throw;
    }
}

// The entry of the device-resident transform of the distributed GPU classes (fft_2d_r2c_device, fft_3d_r2c_device).
// Rejections:
//  - local (nothing is sent; the object, and a transform of it that runs, stay as they are): a call while another
//    transform of the object runs, a call before a successful initialize (std::logic_error). Under correct use they
//    hold or fail alike on every locality (initialize is collective).
//  - per locality (before any communication, but they may differ between localities): a previous transform failed
//    (std::logic_error), the arguments (check_arguments: buffer and stream, std::invalid_argument). With the mailbox
//    exchange such a rejection fails the transform: failure markers go to the peers, whose transform then throws
//    instead of waiting, and the object needs a new initialize. The p2p and all_to_all exchanges cannot tell the
//    peers: nothing is sent, the object stays usable after an argument error, and peers that passed their checks wait
//    in their exchange.
// check_arguments() returns the stream to run on; run(stream) queues the transform and finishes the exchanges. An
// exception from either fails the exchanges (markers with the mailbox exchange, also after finish) and the object.
template <typename CheckArguments, typename Run>
hpx::future<void> device_transform(std::atomic<bool> &busy,
                                   const bool &initialized,
                                   bool &broken,
                                   const int device,
                                   const exchange_list exchanges,
                                   const std::string &what,
                                   CheckArguments &&check_arguments,
                                   Run &&run)
{
    // first: initialize, which writes the flags below, takes the same guard
    const busy_guard guard(busy, what);
    if (!initialized)
    {
        throw std::logic_error(what + " needs a successful initialize: call initialize first");
    }
    // the device is current while this call works; run sets it again after every suspension
    const device_guard current(device);
    if (broken)
    {
        reject_broken(exchanges, what);
    }
    cudaStream_t stream = nullptr;
    try
    {
        stream = check_arguments();
    }
    catch (...)
    {
        bool tells_peers = false;
        for (const device_exchange *ex : exchanges)
        {
            tells_peers = tells_peers || ex->sends_failure_markers();
        }
        if (tells_peers)
        {
            fail_exchanges(exchanges);
            broken = true;
        }
        throw;
    }
    try
    {
        // the future keeps the polling of the CUDA events alive, also if the object is destroyed before it is ready;
        // acquired before the transform, after which only the future itself is made
        auto polling = std::make_shared<cuda_polling>(cuda_polling::acquire());
        run(stream);
        if (testing::take_injected_failure_after_exchange())
        {
            throw std::runtime_error("injected failure after the exchange");
        }
        return (*exchanges.begin())
            ->stream_future(stream)
            .then([polling](hpx::future<void> &&done) { done.get(); });
    }
    catch (...)
    {
        // a failure on this locality (in an exchange or anywhere else in the transform): the peers of the mailbox
        // exchange would wait for its rows
        fail_exchanges(exchanges);
        broken = true;
        throw;
    }
}

// The entry of the host API transform (fft_2d_r2c, fft_3d_r2c): one at a time per object (busy_guard), `precheck()`
// (local checks of the call), a std::logic_error if a previous transform failed (see reject_broken) or the object
// holds no data (begin_transform), then body(); an exception from it fails the exchanges and the object.
template <typename Precheck, typename Body>
auto host_transform(std::atomic<bool> &busy,
                    bool &ready,
                    bool &broken,
                    const exchange_list exchanges,
                    const std::string &what,
                    Precheck &&precheck,
                    Body &&body) -> decltype(body())
{
    const busy_guard guard(busy, what);
    precheck();
    if (broken)
    {
        reject_broken(exchanges, what);
    }
    begin_transform(ready, what);
    try
    {
        return body();
    }
    catch (...)
    {
        fail_exchanges(exchanges);
        broken = true;
        throw;
    }
}
}  // namespace hpxfft::util
#endif  // hpxfft_util_device_api_H_INCLUDED

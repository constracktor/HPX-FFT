#pragma once
#ifndef hpxfft_util_cuda_stream_H_INCLUDED
#define hpxfft_util_cuda_stream_H_INCLUDED

#include "cuda_check.hpp"
#include <utility>

namespace hpxfft::util
{
// Owning non-blocking CUDA stream (created on the device that is current at construction).
class cuda_stream
{
  public:
    cuda_stream() = default;

    explicit cuda_stream(bool create)
    {
        if (create)
        {
            HPXFFT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        }
    }

    cuda_stream(const cuda_stream &) = delete;
    cuda_stream &operator=(const cuda_stream &) = delete;

    cuda_stream(cuda_stream &&o) noexcept :
        stream_(std::exchange(o.stream_, nullptr))
    { }

    cuda_stream &operator=(cuda_stream &&o) noexcept
    {
        if (this != &o)
        {
            release();
            stream_ = std::exchange(o.stream_, nullptr);
        }
        return *this;
    }

    ~cuda_stream() { release(); }

    cudaStream_t get() const noexcept { return stream_; }

  private:
    void release() noexcept
    {
        if (stream_ != nullptr)
        {
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    cudaStream_t stream_ = nullptr;
};

// Synchronizes a stream when it leaves its scope, also by an exception: declared after memory that work queued on the
// stream uses (it is destroyed first), it keeps that memory alive until the work is done. Pooled memory (the rows of
// the GPU exchange) is reused as soon as it is freed. Blocks the calling worker while work is pending.
class stream_sync_guard
{
  public:
    explicit stream_sync_guard(cudaStream_t stream) noexcept :
        stream_(stream)
    { }

    stream_sync_guard(const stream_sync_guard &) = delete;
    stream_sync_guard &operator=(const stream_sync_guard &) = delete;

    ~stream_sync_guard() { cudaStreamSynchronize(stream_); }

  private:
    cudaStream_t stream_;
};

// Like stream_sync_guard, but waits only for the work queued on the stream up to mark() (an event recorded there): work
// queued later on the same stream (by the caller of a device-resident transform, after it returned) is not waited
// for. Before mark() it synchronizes the whole stream. Declared after the memory the marked work uses (destroyed
// first). Blocks the calling worker while the marked work is pending.
class event_sync_guard
{
  public:
    explicit event_sync_guard(cudaStream_t stream) :
        stream_(stream)
    {
        HPXFFT_CUDA_CHECK(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
    }

    event_sync_guard(const event_sync_guard &) = delete;
    event_sync_guard &operator=(const event_sync_guard &) = delete;

    // the work queued on the stream so far is what the guard waits for
    void mark()
    {
        HPXFFT_CUDA_CHECK(cudaEventRecord(event_, stream_));
        marked_ = true;
    }

    ~event_sync_guard()
    {
        if (marked_)
        {
            cudaEventSynchronize(event_);
        }
        else
        {
            cudaStreamSynchronize(stream_);
        }
        cudaEventDestroy(event_);
    }

  private:
    cudaStream_t stream_;
    cudaEvent_t event_ = nullptr;
    bool marked_ = false;
};

// Owning CUDA event with the elapsed time between two events in seconds (timing enabled; an event made with
// timing = false only orders or waits, which is cheaper: cudaEventDisableTiming).
class cuda_event
{
  public:
    cuda_event() = default;

    explicit cuda_event(bool create, bool timing = true)
    {
        if (create)
        {
            HPXFFT_CUDA_CHECK(cudaEventCreateWithFlags(&event_, timing ? cudaEventDefault : cudaEventDisableTiming));
        }
    }

    cuda_event(const cuda_event &) = delete;
    cuda_event &operator=(const cuda_event &) = delete;

    cuda_event(cuda_event &&o) noexcept :
        event_(std::exchange(o.event_, nullptr))
    { }

    cuda_event &operator=(cuda_event &&o) noexcept
    {
        if (this != &o)
        {
            release();
            event_ = std::exchange(o.event_, nullptr);
        }
        return *this;
    }

    ~cuda_event() { release(); }

    void record(cudaStream_t stream) const { HPXFFT_CUDA_CHECK(cudaEventRecord(event_, stream)); }

    cudaEvent_t get() const noexcept { return event_; }

    explicit operator bool() const noexcept { return event_ != nullptr; }

    // seconds from `start` to `stop`; both must have completed
    static double elapsed(const cuda_event &start, const cuda_event &stop)
    {
        float ms = 0.0f;
        HPXFFT_CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, stop.event_));
        return static_cast<double>(ms) * 1e-3;
    }

  private:
    void release() noexcept
    {
        if (event_ != nullptr)
        {
            cudaEventDestroy(event_);
            event_ = nullptr;
        }
    }

    cudaEvent_t event_ = nullptr;
};
}  // namespace hpxfft::util
#endif  // hpxfft_util_cuda_stream_H_INCLUDED

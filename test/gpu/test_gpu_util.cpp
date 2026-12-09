#include "../../core/include/hpxfft/util/cuda_check.hpp"
#include "../../core/include/hpxfft/util/cuda_stream.hpp"
#include "../../core/include/hpxfft/util/device_vector_2d.hpp"
#include "../../core/include/hpxfft/util/host_registration.hpp"
#include "../../core/include/hpxfft/util/vector_2d.hpp"
#include <vector>
#include "common_gpu.hpp"
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <utility>

TEST_CASE("stream_sync_guard waits for the queued work when an exception leaves its scope", "[gpu][util]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    hpxfft::util::cuda_stream stream(true);
    std::atomic<bool> done{ false };
    try
    {
        const hpxfft::util::stream_sync_guard guard(stream.get());
        // slow work on the stream, still running when the exception leaves the scope
        HPXFFT_CUDA_CHECK(cudaLaunchHostFunc(
            stream.get(),
            [](void *flag)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                static_cast<std::atomic<bool> *>(flag)->store(true);
            },
            &done));
        throw std::runtime_error("unwind");
    }
    catch (const std::runtime_error &)
    { }
    CHECK(done.load());
    CHECK(cudaStreamQuery(stream.get()) == cudaSuccess);
}

TEST_CASE("event_sync_guard waits for the work up to mark only", "[gpu][util]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    hpxfft::util::cuda_stream stream(true);
    std::atomic<bool> marked_done{ false }, release_later{ false };
    const auto start = std::chrono::steady_clock::now();
    {
        hpxfft::util::event_sync_guard guard(stream.get());
        // slow work before the mark: waited for
        HPXFFT_CUDA_CHECK(cudaLaunchHostFunc(
            stream.get(),
            [](void *flag)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                static_cast<std::atomic<bool> *>(flag)->store(true);
            },
            &marked_done));
        guard.mark();
        // work queued after the mark (the caller's): not waited for. It waits for the release below (at most 10 s, so
        // that a guard that wrongly waits for it does not hang the test)
        HPXFFT_CUDA_CHECK(cudaLaunchHostFunc(
            stream.get(),
            [](void *flag)
            {
                for (int i = 0; i < 10000 && !static_cast<std::atomic<bool> *>(flag)->load(); ++i)
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            },
            &release_later));
    }
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    CHECK(marked_done.load());
    CHECK(waited < 5.0);
    CHECK(cudaStreamQuery(stream.get()) == cudaErrorNotReady);
    release_later.store(true);
    HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    // an exception before mark: the whole stream is waited for
    std::atomic<bool> done{ false };
    try
    {
        hpxfft::util::event_sync_guard guard(stream.get());
        HPXFFT_CUDA_CHECK(cudaLaunchHostFunc(
            stream.get(),
            [](void *flag)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                static_cast<std::atomic<bool> *>(flag)->store(true);
            },
            &done));
        throw std::runtime_error("unwind");
    }
    catch (const std::runtime_error &)
    {
    }
    CHECK(done.load());
    CHECK(cudaStreamQuery(stream.get()) == cudaSuccess);
}

TEST_CASE("a moved-from device_vector_2d is empty", "[gpu][util]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    hpxfft::util::cuda_stream stream(true);
    using matrix = hpxfft::util::device_vector_2d<double>;
    matrix a(3, 4, stream.get());
    const double *storage = a.data();
    matrix b(std::move(a));
    CHECK(b.n_row() == 3);
    CHECK(b.n_col() == 4);
    CHECK(b.data() == storage);
    CHECK(a.n_row() == 0);
    CHECK(a.n_col() == 0);
    CHECK(a.size() == 0);
    CHECK(a.data() == nullptr);
    matrix c(2, 2, stream.get());
    c = std::move(b);
    CHECK(c.n_row() == 3);
    CHECK(c.n_col() == 4);
    CHECK(c.data() == storage);
    CHECK(b.n_row() == 0);
    CHECK(b.n_col() == 0);
    CHECK(b.size() == 0);
    CHECK(b.data() == nullptr);
    // a moved-from matrix copies nothing to the host
    hpxfft::util::vector_2d<double> host;
    b.to_host(host, stream.get());
    CHECK(host.size() == 0);
    HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
}

namespace
{
cudaMemoryType memory_type(const void *p)
{
    cudaPointerAttributes a;
    HPXFFT_CUDA_CHECK(cudaPointerGetAttributes(&a, p));
    return a.type;
}
}  // namespace

TEST_CASE("host_registration page-locks a host buffer for its scope only", "[gpu][util]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    hpxfft::util::cuda_stream stream(true);
    constexpr std::size_t n = 1 << 20;
    hpxfft::util::vector_2d<double> host(2, n / 2, 1.5);
    double *device = nullptr;
    HPXFFT_CUDA_CHECK(cudaMalloc(&device, n * sizeof(double)));
    CHECK(memory_type(host.data()) == cudaMemoryTypeUnregistered);
    try
    {
        const hpxfft::util::host_registration pinned(host.data(), host.size() * sizeof(double), stream.get());
        CHECK(pinned.registered());
        CHECK(memory_type(host.data()) == cudaMemoryTypeHost);
        // a copy still queued when an exception leaves the scope: done before the buffer is unlocked
        HPXFFT_CUDA_CHECK(
            cudaMemcpyAsync(device, host.data(), n * sizeof(double), cudaMemcpyHostToDevice, stream.get()));
        HPXFFT_CUDA_CHECK(
            cudaMemcpyAsync(host.data(), device, n * sizeof(double), cudaMemcpyDeviceToHost, stream.get()));
        throw std::runtime_error("unwind");
    }
    catch (const std::runtime_error &)
    {
    }
    CHECK(cudaStreamQuery(stream.get()) == cudaSuccess);
    CHECK(memory_type(host.data()) == cudaMemoryTypeUnregistered);
    CHECK(host(1, n / 2 - 1) == 1.5);
    // a buffer the caller registered itself stays registered
    HPXFFT_CUDA_CHECK(cudaHostRegister(host.data(), host.size() * sizeof(double), cudaHostRegisterDefault));
    {
        const hpxfft::util::host_registration pinned(host.data(), host.size() * sizeof(double), stream.get());
        CHECK(!pinned.registered());
    }
    CHECK(memory_type(host.data()) == cudaMemoryTypeHost);
    HPXFFT_CUDA_CHECK(cudaHostUnregister(host.data()));
    // nothing to register
    const hpxfft::util::host_registration empty(nullptr, 0, stream.get());
    CHECK(!empty.registered());
    HPXFFT_CUDA_CHECK(cudaFree(device));
}

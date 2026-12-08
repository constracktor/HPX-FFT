#include "../../core/include/hpxfft/util/cuda_check.hpp"
#include "../../core/include/hpxfft/util/cuda_stream.hpp"
#include "common_gpu.hpp"
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>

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

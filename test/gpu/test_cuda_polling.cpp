#include "../../core/include/hpxfft/util/cuda_check.hpp"
#include "../../core/include/hpxfft/util/cuda_polling.hpp"
#include "common_gpu.hpp"
#include <chrono>
#include <hpx/async_cuda/cuda_future.hpp>
#include <hpx/hpx_init.hpp>
#include <utility>

using hpxfft::util::cuda_polling;

namespace
{
// set by the entrypoint once all its checks ran
bool entrypoint_completed = false;

// a future of an event on the stream becomes ready (only while the polling of CUDA events is on)
bool event_future_ready(cudaStream_t stream, int device)
{
    auto f = hpx::cuda::experimental::detail::get_future_with_event(stream, device);
    const bool ready = f.wait_for(std::chrono::seconds(10)) == hpx::future_status::ready;
    if (ready)
    {
        f.get();
    }
    return ready;
}

int entrypoint(int, char **)
{
    int device = 0;
    HPXFFT_CUDA_CHECK(cudaGetDevice(&device));
    cudaStream_t stream;
    HPXFFT_CUDA_CHECK(cudaStreamCreate(&stream));
    {
        cuda_polling none;
        CHECK_FALSE(none);
    }
    // acquire, release, acquire again: the polling is on again after the last reference was released
    {
        cuda_polling first = cuda_polling::acquire();
        CHECK(first);
        CHECK(event_future_ready(stream, device));
    }
    {
        cuda_polling again = cuda_polling::acquire();
        CHECK(again);
        CHECK(event_future_ready(stream, device));
    }
    // a moved handle carries the reference: destroying the moved-from handle releases nothing
    {
        cuda_polling target;
        {
            cuda_polling source = cuda_polling::acquire();
            target = std::move(source);
            CHECK_FALSE(source);
            CHECK(target);
        }
        CHECK(event_future_ready(stream, device));
        cuda_polling constructed(std::move(target));
        CHECK_FALSE(target);
        CHECK(constructed);
        CHECK(event_future_ready(stream, device));
        // move assignment onto a handle that holds a reference releases that one (two references, then one)
        cuda_polling other = cuda_polling::acquire();
        other = std::move(constructed);
        CHECK(other);
        CHECK_FALSE(constructed);
        CHECK(event_future_ready(stream, device));
    }
    // all released: a new reference turns the polling on once more
    {
        cuda_polling last = cuda_polling::acquire();
        CHECK(event_future_ready(stream, device));
    }
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(stream));
    entrypoint_completed = true;
    return hpx::finalize();
}
}  // namespace

TEST_CASE("cuda_polling references: acquire, release, acquire again, move", "[gpu][util]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    entrypoint_completed = false;
    REQUIRE(hpx::init(&entrypoint, 0, nullptr) == 0);
    REQUIRE(entrypoint_completed);
}

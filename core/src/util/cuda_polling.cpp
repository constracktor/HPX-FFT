#include "../../include/hpxfft/util/cuda_polling.hpp"

#include <cstddef>
#include <hpx/async_cuda/cuda_polling_helper.hpp>
#include <mutex>

namespace
{
std::mutex &polling_mutex()
{
    static std::mutex m;
    return m;
}

// number of references and the registration of HPX while there is at least one. Not destroyed at exit: a reference
// still held then must not unregister from a runtime that is gone.
std::size_t polling_count = 0;
hpx::cuda::experimental::enable_user_polling *polling = nullptr;
}  // namespace

hpxfft::util::cuda_polling hpxfft::util::cuda_polling::acquire()
{
    std::lock_guard<std::mutex> lock(polling_mutex());
    if (polling_count == 0)
    {
        polling = new hpx::cuda::experimental::enable_user_polling();
    }
    ++polling_count;
    cuda_polling handle;
    handle.held_ = true;
    return handle;
}

void hpxfft::util::cuda_polling::release() noexcept
{
    if (!held_)
    {
        return;
    }
    held_ = false;
    std::lock_guard<std::mutex> lock(polling_mutex());
    if (--polling_count == 0)
    {
        delete polling;
        polling = nullptr;
    }
}

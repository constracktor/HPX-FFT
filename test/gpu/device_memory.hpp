#pragma once
// Device memory accounting of the device-resident GPU tests (inplace mode): the default memory pool of the current
// device, which the classes allocate from (cudaMallocAsync), and the free memory of the device (cudaMemGetInfo, which
// also sees plain cudaMalloc allocations, but of every process on the device).
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <hpx/modules/collectives.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace device_memory
{
inline void check(cudaError_t e, const char *what)
{
    if (e != cudaSuccess)
    {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

inline cudaMemPool_t default_pool()
{
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    cudaMemPool_t pool;
    check(cudaDeviceGetDefaultMemPool(&pool, device), "cudaDeviceGetDefaultMemPool");
    return pool;
}

inline std::uint64_t pool_attribute(cudaMemPoolAttr attribute)
{
    std::uint64_t value = 0;
    check(cudaMemPoolGetAttribute(default_pool(), attribute, &value), "cudaMemPoolGetAttribute");
    return value;
}

// after all device work of this process
struct state
{
    std::size_t free = 0;        // free memory of the device
    std::uint64_t used = 0;      // bytes allocated from the pool
    std::uint64_t reserved = 0;  // bytes the pool holds from the device
};

inline state now()
{
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    state s;
    std::size_t total = 0;
    check(cudaMemGetInfo(&s.free, &total), "cudaMemGetInfo");
    s.used = pool_attribute(cudaMemPoolAttrUsedMemCurrent);
    s.reserved = pool_attribute(cudaMemPoolAttrReservedMemCurrent);
    return s;
}

// Bytes the device lost from `before` to `after` that are not memory of the pool: plain allocations (cudaMalloc,
// cuFFT, ...) of this process, and of every other process on the device.
inline long long plain_growth(const state &before, const state &after)
{
    return (static_cast<long long>(before.free) - static_cast<long long>(after.free))
           - (static_cast<long long>(after.reserved) - static_cast<long long>(before.reserved));
}

// the high-water mark of the pool starts again from the bytes in use now
inline void reset_high()
{
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::uint64_t zero = 0;
    check(cudaMemPoolSetAttribute(default_pool(), cudaMemPoolAttrUsedMemHigh, &zero), "cudaMemPoolSetAttribute");
}

inline std::uint64_t high()
{
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    return pool_attribute(cudaMemPoolAttrUsedMemHigh);
}

// Collective: whether another locality uses the same GPU (PCI bus id), e.g. more localities than GPUs on the node.
// The free memory of the device then includes the allocations of that locality.
inline bool gpu_shared(const std::string &basename)
{
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    char id[64] = { 0 };
    check(cudaDeviceGetPCIBusId(id, sizeof(id), device), "cudaDeviceGetPCIBusId");
    const std::size_t n = hpx::get_num_localities(hpx::launch::sync), me = hpx::get_locality_id();
    const std::vector<std::string> ids =
        hpx::collectives::all_gather(
            basename.c_str(), std::string(id), hpx::collectives::num_sites_arg(n), hpx::collectives::this_site_arg(me))
            .get();
    for (std::size_t i = 0; i < ids.size(); ++i)
    {
        if (i != me && ids[i] == ids[me])
        {
            return true;
        }
    }
    return false;
}
}  // namespace device_memory

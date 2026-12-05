#pragma once
// Helpers of the GPU tests: they are skipped (not failed) on machines without a CUDA device.
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime.h>

inline bool have_cuda_device()
{
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

#define HPXFFT_REQUIRE_CUDA_DEVICE()                                                                                   \
    do {                                                                                                               \
        if (!have_cuda_device())                                                                                       \
        {                                                                                                              \
            SKIP("no CUDA device");                                                                                    \
        }                                                                                                              \
    } while (0)

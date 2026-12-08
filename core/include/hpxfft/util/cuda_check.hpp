#pragma once
#ifndef hpxfft_util_cuda_check_H_INCLUDED
#define hpxfft_util_cuda_check_H_INCLUDED

#include <cuda_runtime.h>
#include <cufft.h>
#include <stdexcept>
#include <string>

namespace hpxfft::util
{
inline const char *cufft_result_name(const cufftResult r)
{
    switch (r)
    {
        case CUFFT_SUCCESS:                   return "CUFFT_SUCCESS";
        case CUFFT_INVALID_PLAN:              return "CUFFT_INVALID_PLAN";
        case CUFFT_ALLOC_FAILED:              return "CUFFT_ALLOC_FAILED";
        case CUFFT_INVALID_TYPE:              return "CUFFT_INVALID_TYPE";
        case CUFFT_INVALID_VALUE:             return "CUFFT_INVALID_VALUE";
        case CUFFT_INTERNAL_ERROR:            return "CUFFT_INTERNAL_ERROR";
        case CUFFT_EXEC_FAILED:               return "CUFFT_EXEC_FAILED";
        case CUFFT_SETUP_FAILED:              return "CUFFT_SETUP_FAILED";
        case CUFFT_INVALID_SIZE:              return "CUFFT_INVALID_SIZE";
        case CUFFT_UNALIGNED_DATA:            return "CUFFT_UNALIGNED_DATA";
        case CUFFT_INCOMPLETE_PARAMETER_LIST: return "CUFFT_INCOMPLETE_PARAMETER_LIST";
        case CUFFT_INVALID_DEVICE:            return "CUFFT_INVALID_DEVICE";
        case CUFFT_PARSE_ERROR:               return "CUFFT_PARSE_ERROR";
        case CUFFT_NO_WORKSPACE:              return "CUFFT_NO_WORKSPACE";
        case CUFFT_NOT_IMPLEMENTED:           return "CUFFT_NOT_IMPLEMENTED";
        case CUFFT_NOT_SUPPORTED:             return "CUFFT_NOT_SUPPORTED";
        default:                              return "CUFFT_UNKNOWN_ERROR";
    }
}

[[noreturn]] inline void throw_cuda_error(const std::string &what, const char *file, const int line)
{
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + what);
}

// Saves the current CUDA device, makes `device` current and restores the saved one on destruction. The current device
// belongs to the OS thread: only for code that does not suspend its HPX thread (no waiting on futures, barriers,
// collectives), which could resume on another worker thread.
struct device_guard
{
    explicit device_guard(const int device) :
        previous_(-1)
    {
        if (cudaGetDevice(&previous_) != cudaSuccess)
        {
            previous_ = -1;
        }
        if (device >= 0 && device != previous_)
        {
            const cudaError_t e = cudaSetDevice(device);
            if (e != cudaSuccess)
            {
                throw std::runtime_error(std::string("cudaSetDevice failed: ") + cudaGetErrorString(e));
            }
        }
    }

    device_guard(const device_guard &) = delete;
    device_guard &operator=(const device_guard &) = delete;

    ~device_guard()
    {
        if (previous_ >= 0)
        {
            cudaSetDevice(previous_);
        }
    }

  private:
    int previous_;
};
}  // namespace hpxfft::util

#define HPXFFT_CUDA_CHECK(expr)                                                                                        \
    do {                                                                                                               \
        const cudaError_t hpxfft_cuda_err_ = (expr);                                                                   \
        if (hpxfft_cuda_err_ != cudaSuccess)                                                                           \
        {                                                                                                              \
            ::hpxfft::util::throw_cuda_error(                                                                          \
                std::string(#expr) + " failed: " + cudaGetErrorString(hpxfft_cuda_err_), __FILE__, __LINE__);          \
        }                                                                                                              \
    } while (0)

#define HPXFFT_CUFFT_CHECK(expr)                                                                                       \
    do {                                                                                                               \
        const cufftResult hpxfft_cufft_err_ = (expr);                                                                  \
        if (hpxfft_cufft_err_ != CUFFT_SUCCESS)                                                                        \
        {                                                                                                              \
            ::hpxfft::util::throw_cuda_error(                                                                          \
                std::string(#expr) + " failed: " + ::hpxfft::util::cufft_result_name(hpxfft_cufft_err_),               \
                __FILE__,                                                                                              \
                __LINE__);                                                                                             \
        }                                                                                                              \
    } while (0)
#endif  // hpxfft_util_cuda_check_H_INCLUDED

#pragma once
#ifndef hpxfft_util_device_mailbox_H_INCLUDED
#define hpxfft_util_device_mailbox_H_INCLUDED

// Mailbox exchange of device rows (the "mailbox" exchange of the GPU classes): the sender calls a plain action on the
// destination locality, which deposits the row (an hpx::thrust::device_vector argument, sent as a device chunk) in a
// mailbox keyed by (exchange name, phase, source site); the receiver takes it out, which frees the slot. In contrast to the get of a channel
// communicator HPX does not copy the received row. For translation units compiled by nvcc (the implementation lives in
// device_mailbox.cu).
#include <cstddef>
#include <hpx/future.hpp>
#include <hpx/modules/thrust.hpp>
#include <hpx/thrust/allocator.hpp>
#include <string>
// Thrust's element construction (the construct1_via_allocator functor that row_policy's for_each_n matches) lives in
// value_initialize_range.h since CUDA 12.8 (CCCL 2.7) and in default_construct_range.h before (CUDA 12.4 to 12.6)
#if __has_include(<thrust/detail/allocator/value_initialize_range.h>)
#include <thrust/detail/allocator/value_initialize_range.h>
#else
#include <thrust/detail/allocator/default_construct_range.h>
#endif
#include <thrust/device_vector.h>
#include <thrust/system/cuda/execution_policy.h>
#include <type_traits>

namespace hpxfft::util::mailbox
{
// Rows are written completely by the pack before they are read (and HPX's receive overwrites them): their elements need
// no initialization. hpx::thrust::device_vector value-initializes in resize, a fill kernel plus a synchronization per
// row. thrust::no_init (CCCL >= 3.1) is not available with CUDA 12.8, so the allocator below skips the construction:
// with a construct(T *) member, Thrust value-initializes through for_each_n on the allocator's system, which the
// overload for row_policy turns into nothing. Every other algorithm on row_policy runs on the CUDA backend like
// thrust::cuda::tag (default stream, synchronous).
struct row_policy : thrust::cuda_cub::execution_policy<row_policy>
{
};

// found by argument-dependent lookup from thrust::for_each_n; more specialized than the CUDA backend's for_each_n
template <class Allocator, class Pointer, class Size>
__host__ __device__ Pointer for_each_n(row_policy &,
                                       Pointer first,
                                       Size n,
                                       thrust::detail::allocator_traits_detail::construct1_via_allocator<Allocator>)
{
    return first + n;
}

// pooled device memory (hpx::thrust::pooled_allocator) without element initialization
template <class T>
struct row_allocator : hpx::thrust::pooled_allocator<T>
{
    static_assert(std::is_trivially_default_constructible_v<T> && std::is_trivially_destructible_v<T>,
                  "row elements are left uninitialized");
    using system_type = row_policy;

    template <class U>
    struct rebind
    {
        using other = row_allocator<U>;
    };

    row_allocator() = default;

    template <class U>
    __host__ __device__ row_allocator(const row_allocator<U> &other)
      : hpx::thrust::pooled_allocator<T>(other)
    {
    }

    // no initialization (see above)
    __host__ __device__ void construct(T *) {}
};

using row_t = thrust::device_vector<double, row_allocator<double>>;

// the row of source site `source` for phase `phase` of the exchange `name`, as a future
hpx::future<row_t> receive(const std::string &name, std::size_t phase, std::size_t source);

// sends `row` to the locality with the id `locality`; the future is ready when the action has run
hpx::future<void>
send(std::size_t locality, const std::string &name, std::size_t phase, std::size_t source, row_t &&row);

// Ends the exchange `name` on this locality (names are not reused: one per initialize): drops its rows that were not
// received (they go back to the pool) and its receives still waiting (broken_promise). With `late` (the exchange did
// not finish: peers may still send) or if something was dropped, later deposits for `name` are dropped as they arrive.
// The mailbox also empties itself in a shutdown function of the runtime, so no row or promise outlives it.
void close(const std::string &name, bool late) noexcept;

// Failure marker: tells the locality `locality` that the site `source` of the exchange `name` failed (sent by a site
// that cannot send its rows any more). Its receives from `source` that have no row then throw std::runtime_error with
// the locality of the sender and `what`, instead of waiting forever. Fire and forget: never waits, never throws.
void fail(std::size_t locality, const std::string &name, std::size_t source, const std::string &what) noexcept;

// entries held on this locality (rows not yet received, receives still waiting, failure markers), for tests and
// diagnostics
std::size_t pending_slots();
}  // namespace hpxfft::util::mailbox
#endif  // hpxfft_util_device_mailbox_H_INCLUDED

#pragma once
#ifndef hpxfft_util_device_mailbox_H_INCLUDED
#define hpxfft_util_device_mailbox_H_INCLUDED

// Mailbox exchange of device rows (the "mailbox" exchange of the GPU classes): the sender calls a plain action on the
// destination locality, which deposits the row (an hpx::thrust::device_vector argument, sent as a device chunk) in a
// mailbox keyed by (exchange name, phase, source site); the receiver takes it out. In contrast to the get of a channel
// communicator HPX does not copy the received row. For translation units compiled by nvcc (the implementation lives in
// device_mailbox.cu).
#include <cstddef>
#include <hpx/future.hpp>
#include <hpx/modules/thrust.hpp>
#include <hpx/thrust/allocator.hpp>
#include <string>

namespace hpxfft::util::mailbox
{
using row_t = hpx::thrust::device_vector<double>;

// the row of source site `source` for phase `phase` of the exchange `name`, as a future
hpx::future<row_t> receive(const std::string &name, std::size_t phase, std::size_t source);

// sends `row` to the locality with the id `locality`; the future is ready when the action has run
hpx::future<void>
send(std::size_t locality, const std::string &name, std::size_t phase, std::size_t source, row_t &&row);
}  // namespace hpxfft::util::mailbox
#endif  // hpxfft_util_device_mailbox_H_INCLUDED

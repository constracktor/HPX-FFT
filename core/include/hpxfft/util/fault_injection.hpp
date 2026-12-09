#pragma once
#ifndef hpxfft_util_fault_injection_H_INCLUDED
#define hpxfft_util_fault_injection_H_INCLUDED

// Test only (GPU builds): makes the exchange of the distributed GPU classes fail on this locality, to test that the
// peers of a mailbox exchange stop with an error instead of waiting for rows that never come.
namespace hpxfft::util::testing
{
// the next exchange (p2p or mailbox) of a distributed GPU class on this locality throws std::runtime_error ("injected
// exchange failure") after it posted its receives and before it sends anything
void inject_exchange_failure();

// used by the exchange: true once after inject_exchange_failure
bool take_injected_exchange_failure() noexcept;

// the next device-resident transform (fft_*_device) of a distributed GPU class on this locality throws
// std::runtime_error ("injected failure after the exchange") after its exchanges finished, before it returns its future
void inject_failure_after_exchange();

// used by the device-resident transform: true once after inject_failure_after_exchange
bool take_injected_failure_after_exchange() noexcept;
}  // namespace hpxfft::util::testing
#endif  // hpxfft_util_fault_injection_H_INCLUDED

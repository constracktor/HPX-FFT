#pragma once
#ifndef hpxfft_util_device_exchange_H_INCLUDED
#define hpxfft_util_device_exchange_H_INCLUDED

// Exchange of blocks between the GPUs of the localities through hpx::thrust::device_vector parcels, shared by the
// distributed GPU classes. For translation units compiled by nvcc only (the Thrust vectors need it to be allocated;
// HPX's archives compile with nvcc 12.x): the classes hide it behind a pimpl, no public header includes this one.
#include "cuda_check.hpp"
#include "cuda_stream.hpp"
#include "device_buffer.hpp"
#include "device_mailbox.hpp"
#include "fault_injection.hpp"
#include <algorithm>
#include <cstdlib>
#include <exception>
#include <functional>
#include <hpx/async_cuda/cuda_future.hpp>
#include <hpx/modules/collectives.hpp>
#include <hpx/modules/thrust.hpp>
#include <hpx/thrust/allocator.hpp>
#include <hpx/thrust/serialization/device_vector.hpp>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hpxfft::util
{
// Rows of the exchange: interleaved (re, im) doubles in pooled device memory, not initialized; HPX sends them as device
// chunks.
using comm_row_t = mailbox::row_t;

inline const double2 *as_double2(const comm_row_t &row)
{
    return reinterpret_cast<const double2 *>(thrust::raw_pointer_cast(row.data()));
}

inline double2 *as_double2(comm_row_t &row)
{
    return reinterpret_cast<double2 *>(thrust::raw_pointer_cast(row.data()));
}

// A row of `count` complex values, uninitialized (no device work): the pack must write all of it.
inline comm_row_t make_row(const std::size_t count)
{
    comm_row_t row;
    row.resize(2 * count);
    return row;
}

// The CUDA device of a locality: `requested` if >= 0, else SLURM_LOCALID modulo the visible devices, else the current
// one. HPX allocates received device rows on the device that is current on its threads, so a locality should see
// exactly one device (CUDA_VISIBLE_DEVICES, --gpu-bind=single:1).
inline int select_device(const int requested)
{
    int count = 0;
    HPXFFT_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0)
    {
        throw std::runtime_error("no CUDA device");
    }
    if (requested >= 0)
    {
        if (requested >= count)
        {
            throw std::invalid_argument("device " + std::to_string(requested) + " does not exist");
        }
        return requested;
    }
    if (count > 1)
    {
        if (const char *local = std::getenv("SLURM_LOCALID"))
        {
            return std::atoi(local) % count;
        }
    }
    int current = 0;
    HPXFFT_CUDA_CHECK(cudaGetDevice(&current));
    return current;
}

class device_exchange
{
  public:
    device_exchange() = default;
    device_exchange(const device_exchange &) = delete;
    device_exchange &operator=(const device_exchange &) = delete;

    ~device_exchange() { close_mailbox(); }

    // `flag`: "p2p" (per-peer channel communicator named `basename`, collective), "all_to_all"
    // (hpx::collectives::all_to_all by name, at least three sites) or "mailbox" (plain action that deposits the row in
    // the mailbox of the destination, see device_mailbox.hpp). Failures: only the mailbox exchange tells the peers
    // when a site fails (fail()); with p2p and all_to_all a site that throws before it sent its rows leaves its peers
    // waiting forever in their get / all_to_all (nothing cancels them). The sites 0 .. n - 1 of the exchange are the localities
    // `site_to_locality[site]` (default: the same numbers).
    void initialize(const std::string &basename_,
                    const std::size_t num_localities_,
                    const std::size_t this_locality_,
                    const int device_,
                    const std::string &flag,
                    std::vector<std::size_t> site_to_locality_ = {})
    {
        close_mailbox();
        basename = basename_;
        num_localities = num_localities_;
        this_locality = this_locality_;
        device = device_;
        all_to_all = flag == "all_to_all";
        mailbox_mode = flag == "mailbox";
        site_to_locality = std::move(site_to_locality_);
        open = mailbox_mode;
        failed = false;
        broken = false;
        in_transform = false;
        begun = false;
        epoch = 0;
        if (site_to_locality.empty())
        {
            for (std::size_t i = 0; i < num_localities; ++i)
            {
                site_to_locality.push_back(i);
            }
        }
        channel.reset();
        recv_streams.clear();
        HPXFFT_CUDA_CHECK(cudaSetDevice(device));
        for (std::size_t i = 0; i < num_localities; ++i)
        {
            recv_streams.emplace_back(true);
        }
        if (flag == "p2p")
        {
            channel.emplace(hpx::collectives::create_channel_communicator(
                hpx::launch::sync,
                basename.c_str(),
                hpx::collectives::num_sites_arg(num_localities),
                hpx::collectives::this_site_arg(this_locality)));
        }
    }

    // frees the streams and the communicator, and the slots of the mailbox exchange
    void reset()
    {
        close_mailbox();
        channel.reset();
        recv_streams.clear();
    }

    // Phases of one transform: exchange(phase) takes phase < max_phases.
    static constexpr std::size_t max_phases = 8;

    // Starts a transform on the exchange (collective: every site calls it once per transform, before its first
    // exchange). The first transform after initialize keeps the epoch 0, every further one takes the next epoch: the
    // exchanges of a transform carry the tag epoch * max_phases + phase (mailbox phase, channel tag, all_to_all
    // generation - 1), so rows of different transforms never meet, and the mailbox exchange is open again (rows may
    // arrive until finish). Without begin the exchange runs one transform per initialize (epoch 0) as before. Throws
    // std::logic_error if the previous transform neither finished nor failed, or after a failure (fail(): initialize
    // again).
    void begin()
    {
        if (broken)
        {
            throw std::logic_error("device_exchange: a transform failed on this exchange, initialize it again");
        }
        if (in_transform)
        {
            throw std::logic_error("device_exchange: begin before the previous transform finished");
        }
        if (begun)
        {
            ++epoch;
        }
        begun = true;
        in_transform = true;
        open = mailbox_mode;
    }

    // tag of `phase` in the current transform (std::logic_error if phase >= max_phases)
    std::size_t tag(const std::size_t phase) const
    {
        if (phase >= max_phases)
        {
            throw std::logic_error("device_exchange: phase " + std::to_string(phase) + " >= max_phases");
        }
        return epoch * max_phases + phase;
    }

    // Makes the receive streams wait for `event` (cudaStreamWaitEvent): the unpack kernels of the next exchange then
    // start after the work that event marks (e.g. the end of the previous transform, which may still read the buffer
    // they write).
    void streams_wait(cudaEvent_t event) const
    {
        for (const cuda_stream &s : recv_streams)
        {
            HPXFFT_CUDA_CHECK(cudaStreamWaitEvent(s.get(), event, 0));
        }
    }

    // The transform is done with the exchange: every row sent to this locality was received (no late deposits).
    void finish()
    {
        open = false;
        in_transform = false;
    }

    // To be called in a handler of the exception that ends the transform on this locality (also one thrown outside
    // the exchange, before begin or after finish): this site takes part in no further transform of the exchange
    // (until initialize). For the mailbox exchange a failure marker (with the message of the exception) goes to every
    // peer, whose receives from this site that have no row then throw instead of waiting for rows that never come;
    // those peers fail in turn and tell their own peers (the other group of the pencil). The markers are sent once
    // per initialize, also after finish: a marker is not tied to a transform, rows this site already sent stay
    // valid (a peer still receives them), only the receives of later rows throw (the next transform of a peer that
    // completed this one). Never waits, never throws. The p2p and all_to_all exchanges have no such side channel:
    // their peers wait (see the README, GPU support).
    void fail() noexcept
    {
        broken = true;
        in_transform = false;
        open = false;
        if (!mailbox_mode || failed)
        {
            return;
        }
        failed = true;
        std::string what = "unknown error";
        try
        {
            if (const std::exception_ptr current = std::current_exception())
            {
                std::rethrow_exception(current);
            }
        }
        catch (const std::exception &e)
        {
            try
            {
                what = e.what();
            }
            catch (...)
            {
            }
        }
        catch (...)
        {
        }
        for (std::size_t site = 0; site < num_localities; ++site)
        {
            if (site != this_locality)
            {
                mailbox::fail(site_to_locality[site], basename, this_locality, what);
            }
        }
    }

    // whether fail() tells the peers (the mailbox exchange)
    bool sends_failure_markers() const noexcept { return mailbox_mode; }

    void set_device() const { HPXFFT_CUDA_CHECK(cudaSetDevice(device)); }

    hpx::future<void> stream_future(cudaStream_t s) const
    {
        return hpx::cuda::experimental::detail::get_future_with_event(s, device);
    }

    // Exchange of one phase. rows[d] (d != this locality; all of them for all_to_all) holds the block for locality d
    // and is sent; `unpack(src, block, stream)` enqueues the kernel that moves the block received from locality `src`
    // to its place and runs on a stream of its own, so the unpacking of one block overlaps the transfer of the others.
    // Returns when all blocks are unpacked. `pack_done` is ready once the rows were written (they must not be
    // serialized before).
    using unpack_fn = std::function<void(std::size_t, const double2 *, cudaStream_t)>;

    void exchange(
        const std::size_t phase, std::vector<comm_row_t> &rows, hpx::future<void> pack_done, const unpack_fn &unpack)
    {
        if (all_to_all)
        {
            exchange_all_to_all(tag(phase), rows, std::move(pack_done), unpack);
        }
        else
        {
            exchange_p2p(tag(phase), rows, std::move(pack_done), unpack);
        }
    }

  private:
    // drops the slots of the mailbox exchange left by a transform that failed or did not run (no pooled row stays in
    // the mailbox); if it did not finish, rows peers still send are dropped as they arrive
    void close_mailbox() noexcept
    {
        if (mailbox_mode && !basename.empty())
        {
            mailbox::close(basename, open || failed);
        }
        open = false;
    }

    // unpacks a received row on the stream of its source and returns a future of the end of the unpack kernel; the row
    // (and the peer to peer copy of a row that landed on another device) stays alive until then
    hpx::future<void> handle_received(const std::size_t src, comm_row_t row, const unpack_fn &unpack)
    {
        set_device();
        cudaStream_t s = recv_streams[src].get();
        struct received
        {
            comm_row_t row;
            std::optional<device_buffer<double2>> local;
        };
        // owned outside the try block: on an exception the copy and kernels already queued on s may still use the
        // row, which the pool reuses as soon as it is freed
        auto kept = std::make_shared<received>(received{ std::move(row), std::nullopt });
        try
        {
            // HPX allocates the received row on a device of its choice: a row on another device is copied over (peer
            // to peer) first
            cudaPointerAttributes attr;
            HPXFFT_CUDA_CHECK(cudaPointerGetAttributes(&attr, thrust::raw_pointer_cast(kept->row.data())));
            const double2 *block = as_double2(kept->row);
            if (attr.type == cudaMemoryTypeDevice && attr.device != device)
            {
                kept->local.emplace(kept->row.size() / 2, s);
                HPXFFT_CUDA_CHECK(cudaMemcpyPeerAsync(
                    kept->local->data(), device, block, attr.device, kept->row.size() * sizeof(double), s));
                block = kept->local->data();
            }
            unpack(src, block, s);
            return stream_future(s).then([kept](hpx::future<void> &&done) { done.get(); });
        }
        catch (...)
        {
            cudaStreamSynchronize(s);
            throw;
        }
    }

    // key: the tag of the phase in the current transform (see tag)
    void exchange_p2p(
        const std::size_t key, std::vector<comm_row_t> &rows, hpx::future<void> pack_done, const unpack_fn &unpack)
    {
        const std::size_t L = num_localities, me = this_locality;
        std::vector<hpx::future<void>> unpacked;
        std::vector<hpx::future<void>> sends;
        // no reallocation (and with it no bad_alloc) between posting a receive and storing its future
        unpacked.reserve(L);
        sends.reserve(L);
        std::exception_ptr failure;
        try
        {
            // post the receives first: they do not depend on the packing
            for (std::size_t k = 1; k < L; ++k)
            {
                const std::size_t src = (me + L - k) % L;
                hpx::future<comm_row_t> incoming =
                    mailbox_mode ? mailbox::receive(basename, key, src)
                                 : hpx::collectives::get<comm_row_t>(
                                       *channel, hpx::collectives::that_site_arg(src), hpx::collectives::tag_arg(key));
                unpacked.push_back(incoming.then([this, src, &unpack](hpx::future<comm_row_t> &&f)
                                                 { return handle_received(src, f.get(), unpack); }));
            }
            if (testing::take_injected_exchange_failure())
            {
                throw std::runtime_error("injected exchange failure");
            }
            pack_done.get();
            // the wait may resume this HPX thread on a worker thread with another current device: the sends allocate
            set_device();
            for (std::size_t k = 1; k < L; ++k)
            {
                const std::size_t dst = (me + k) % L;
                if (mailbox_mode)
                {
                    sends.push_back(mailbox::send(site_to_locality[dst], basename, key, me, std::move(rows[dst])));
                }
                else
                {
                    sends.push_back(hpx::collectives::set(
                        *channel,
                        hpx::collectives::that_site_arg(dst),
                        std::move(rows[dst]),
                        hpx::collectives::tag_arg(key)));
                }
            }
        }
        catch (...)
        {
            // A peer waits for the rows of this locality, and this locality below for the rows of its peers, which
            // may have failed alike: the failure markers go out first.
            failure = std::current_exception();
            fail();
        }
        if (failure)
        {
            // the packing still writes the rows, which the caller frees during the unwinding; the continuations of
            // the posted receives use this object and `unpack`: all of it must be done before the exception leaves
            // this frame. Waited for outside the handler: the HPX thread may resume on another worker thread, which
            // does not know the exception being handled (a rethrow there terminates).
            if (pack_done.valid())
            {
                pack_done.wait();
            }
            hpx::wait_all_nothrow(unpacked);
            hpx::wait_all_nothrow(sends);
            std::rethrow_exception(failure);
        }
        // all of them first, then the first exception (if any)
        hpx::wait_all_nothrow(unpacked);
        hpx::wait_all_nothrow(sends);
        for (auto &f : unpacked)
        {
            f.get();
        }
        for (auto &f : sends)
        {
            f.get();
        }
    }

    // all_to_all of HPX: all rows (the one for this locality included) in one call, unpacked when all have arrived
    void exchange_all_to_all(
        const std::size_t key, std::vector<comm_row_t> &rows, hpx::future<void> pack_done, const unpack_fn &unpack)
    {
        pack_done.get();
        std::vector<comm_row_t> received =
            hpx::collectives::all_to_all(
                basename.c_str(),
                std::move(rows),
                hpx::collectives::num_sites_arg(num_localities),
                hpx::collectives::this_site_arg(this_locality),
                hpx::collectives::generation_arg(key + 1),
                hpx::collectives::root_site_arg(0),
                hpx::collectives::pairwise_threshold_arg(0))
                .get();
        std::vector<hpx::future<void>> unpacked;
        unpacked.reserve(num_localities);
        std::exception_ptr failure;
        try
        {
            // like the rows of the p2p exchange: a row on another device is copied over first, every row stays alive
            // until its unpacking is done
            for (std::size_t src = 0; src < num_localities; ++src)
            {
                unpacked.push_back(handle_received(src, std::move(received[src]), unpack));
            }
        }
        catch (...)
        {
            failure = std::current_exception();
        }
        // outside the handler (see exchange_p2p)
        hpx::wait_all_nothrow(unpacked);
        if (failure)
        {
            std::rethrow_exception(failure);
        }
        for (auto &f : unpacked)
        {
            f.get();
        }
    }

    std::string basename;
    std::size_t num_localities = 0, this_locality = 0;
    int device = 0;
    bool all_to_all = false;
    bool mailbox_mode = false;
    bool open = false;    // mailbox exchange initialized, its transform not finished
    bool failed = false;  // failure markers sent
    bool broken = false;        // a transform failed (fail()): begin throws until initialize
    bool in_transform = false;  // begin was called, finish or fail not yet
    bool begun = false;         // begin was called since initialize
    std::size_t epoch = 0;      // transforms since initialize (minus one), see begin
    std::vector<std::size_t> site_to_locality;
    std::vector<cuda_stream> recv_streams;  // one per source locality
    std::optional<hpx::collectives::channel_communicator> channel;
};
}  // namespace hpxfft::util
#endif  // hpxfft_util_device_exchange_H_INCLUDED

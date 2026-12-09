#include "../../include/hpxfft/util/device_mailbox.hpp"
#include "../../include/hpxfft/util/fault_injection.hpp"

#include <hpx/include/actions.hpp>
#include <hpx/include/async.hpp>
#include <hpx/include/components.hpp>
#include <hpx/include/post.hpp>
#include <hpx/include/runtime.hpp>
#include <hpx/thrust/serialization/device_vector.hpp>
#include <atomic>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace
{
using hpxfft::util::mailbox::row_t;
using slot_key = std::tuple<std::string, std::size_t, std::size_t>;
struct slot
{
    hpx::promise<row_t> promise;
    bool filled = false;  // a row or a failure was set
};
using slot_map = std::map<slot_key, slot>;
// failure markers of the exchanges: (name, source site) -> message
using failure_map = std::map<std::pair<std::string, std::size_t>, std::string>;

// The slots of this locality: created by whoever comes first (the deposit or the receive), erased once the receive
// has its row, when the exchange is closed (close) and at the shutdown of the runtime. On the heap and never destroyed:
// the static destruction runs after the runtime is gone, when a promise or a pooled row must not be destroyed any
// more; the shutdown function empties it before.
struct mailbox_state
{
    std::mutex mutex;
    slot_map slots;
    failure_map failures;
    // closed exchanges that may still receive deposits (they did not finish): those are dropped as they arrive
    std::set<std::string> closed;
    bool cleanup_registered = false;
};

mailbox_state &state()
{
    static mailbox_state *const s = new mailbox_state;
    return *s;
}

// shutdown function of the runtime: the rows go back to the pool while it runs, receives still waiting get a
// broken_promise
void clear_all()
{
    mailbox_state &s = state();
    slot_map slots;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        slots.swap(s.slots);
        s.failures.clear();
        s.closed.clear();
        s.cleanup_registered = false;
    }
}

// with the lock held: whether the mailbox may hold a new slot (the runtime runs and empties the mailbox when it shuts
// down)
bool accepting(mailbox_state &s)
{
    if (hpx::is_stopped_or_shutting_down())
    {
        return false;
    }
    if (!s.cleanup_registered)
    {
        try
        {
            hpx::register_shutdown_function(&clear_all);
        }
        catch (...)
        {
            return false;
        }
        s.cleanup_registered = true;
    }
    return true;
}

// runs on the destination locality
void deposit(std::string name, std::size_t phase, std::size_t source, row_t row)
{
    mailbox_state &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!accepting(s) || s.closed.count(name) != 0)
    {
        // late: the row goes back to the pool (after the lock is released)
        return;
    }
    slot &sl = s.slots[{ std::move(name), phase, source }];
    if (!sl.filled)
    {
        sl.promise.set_value(std::move(row));
        sl.filled = true;
    }
}

// runs on the destination locality: the site `source` of the exchange `name` failed, its receives (waiting or
// later ones without a row) throw std::runtime_error(message)
void deposit_failure(std::string name, std::size_t source, std::string message)
{
    mailbox_state &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!accepting(s) || s.closed.count(name) != 0)
    {
        return;
    }
    for (auto it = s.slots.lower_bound(slot_key{ name, 0, 0 }); it != s.slots.end() && std::get<0>(it->first) == name;
         ++it)
    {
        if (std::get<2>(it->first) == source && !it->second.filled)
        {
            it->second.promise.set_exception(std::make_exception_ptr(std::runtime_error(message)));
            it->second.filled = true;
        }
    }
    s.failures.emplace(std::make_pair(std::move(name), source), std::move(message));
}

std::atomic<bool> injected_exchange_failure{ false };
std::atomic<bool> injected_failure_after_exchange{ false };
}  // namespace

HPX_PLAIN_ACTION(deposit, hpxfft_mailbox_deposit_action)
HPX_PLAIN_ACTION(deposit_failure, hpxfft_mailbox_deposit_failure_action)

hpx::future<hpxfft::util::mailbox::row_t>
hpxfft::util::mailbox::receive(const std::string &name, const std::size_t phase, const std::size_t source)
{
    mailbox_state &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!accepting(s))
    {
        return hpx::make_exceptional_future<row_t>(
            std::runtime_error("mailbox receive of '" + name + "': the runtime shuts down"));
    }
    const slot_key key{ name, phase, source };
    auto it = s.slots.find(key);
    if (it == s.slots.end())
    {
        // no row yet: if the source failed, none will come
        if (auto failed = s.failures.find({ name, source }); failed != s.failures.end())
        {
            return hpx::make_exceptional_future<row_t>(std::runtime_error(failed->second));
        }
        it = s.slots.emplace(key, slot{}).first;
    }
    hpx::future<row_t> f = it->second.promise.get_future();
    // the shared state lives on in the future: the slot is erased once it is ready (a row, or a broken promise if the
    // slot was dropped)
    return f.then(
        [key](hpx::future<row_t> &&ready)
        {
            {
                mailbox_state &st = state();
                std::lock_guard<std::mutex> lock(st.mutex);
                st.slots.erase(key);
            }
            return ready.get();
        });
}

hpx::future<void> hpxfft::util::mailbox::send(
    const std::size_t locality, const std::string &name, const std::size_t phase, const std::size_t source, row_t &&row)
{
    return hpx::async<hpxfft_mailbox_deposit_action>(
        hpx::naming::get_id_from_locality_id(locality), name, phase, source, std::move(row));
}

void hpxfft::util::mailbox::close(const std::string &name, const bool late) noexcept
{
    try
    {
        mailbox_state &s = state();
        slot_map dropped;
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            auto first = s.slots.lower_bound(slot_key{ name, 0, 0 });
            auto last = first;
            while (last != s.slots.end() && std::get<0>(last->first) == name)
            {
                ++last;
            }
            for (auto it = first; it != last;)
            {
                auto next = std::next(it);
                dropped.insert(s.slots.extract(it));
                it = next;
            }
            for (auto it = s.failures.lower_bound({ name, 0 }); it != s.failures.end() && it->first.first == name;)
            {
                it = s.failures.erase(it);
            }
            if (late || !dropped.empty())
            {
                s.closed.insert(name);
            }
        }
        // destroyed without the lock: a receive still waiting continues with a broken_promise
    }
    catch (...)
    {
        // only the allocation of a tombstone can fail: the slots of a late deposit are then dropped at the shutdown
    }
}

void hpxfft::util::mailbox::fail(const std::size_t locality,
                                 const std::string &name,
                                 const std::size_t source,
                                 const std::string &what) noexcept
{
    try
    {
        hpx::post<hpxfft_mailbox_deposit_failure_action>(
            hpx::naming::get_id_from_locality_id(locality),
            name,
            source,
            "locality " + std::to_string(hpx::get_locality_id()) + " failed in the mailbox exchange '" + name
                + "': " + what);
    }
    catch (...)
    {
        // the peer is not told: it waits as it would without the marker
    }
}

std::size_t hpxfft::util::mailbox::pending_slots()
{
    mailbox_state &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.slots.size() + s.failures.size();
}

void hpxfft::util::testing::inject_exchange_failure() { injected_exchange_failure.store(true); }

bool hpxfft::util::testing::take_injected_exchange_failure() noexcept
{
    return injected_exchange_failure.load(std::memory_order_relaxed) && injected_exchange_failure.exchange(false);
}

void hpxfft::util::testing::inject_failure_after_exchange() { injected_failure_after_exchange.store(true); }

bool hpxfft::util::testing::take_injected_failure_after_exchange() noexcept
{
    return injected_failure_after_exchange.load(std::memory_order_relaxed)
           && injected_failure_after_exchange.exchange(false);
}

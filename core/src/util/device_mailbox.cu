#include "../../include/hpxfft/util/device_mailbox.hpp"

#include <hpx/include/actions.hpp>
#include <hpx/include/async.hpp>
#include <hpx/include/components.hpp>
#include <hpx/thrust/serialization/device_vector.hpp>
#include <map>
#include <mutex>
#include <tuple>

namespace
{
using slot_key = std::tuple<std::string, std::size_t, std::size_t>;

std::mutex &mailbox_mutex()
{
    static std::mutex m;
    return m;
}

std::map<slot_key, hpx::promise<hpxfft::util::mailbox::row_t>> &mailbox_slots()
{
    static std::map<slot_key, hpx::promise<hpxfft::util::mailbox::row_t>> slots;
    return slots;
}

// runs on the destination locality
void deposit(std::string name, std::size_t phase, std::size_t source, hpxfft::util::mailbox::row_t row)
{
    std::lock_guard<std::mutex> lock(mailbox_mutex());
    // the receiver may not have asked yet: the slot is created by whoever comes first
    mailbox_slots()[{ std::move(name), phase, source }].set_value(std::move(row));
}
}  // namespace

HPX_PLAIN_ACTION(deposit, hpxfft_mailbox_deposit_action)

hpx::future<hpxfft::util::mailbox::row_t>
hpxfft::util::mailbox::receive(const std::string &name, const std::size_t phase, const std::size_t source)
{
    std::lock_guard<std::mutex> lock(mailbox_mutex());
    const slot_key key{ name, phase, source };
    auto &promise = mailbox_slots()[key];
    hpx::future<row_t> f = promise.get_future();
    // the shared state lives on in the future; the slot is not needed after the row arrived (erased when it is ready)
    return f.then(
        [key](hpx::future<row_t> &&ready)
        {
            row_t row = ready.get();
            std::lock_guard<std::mutex> lock(mailbox_mutex());
            mailbox_slots().erase(key);
            return row;
        });
}

hpx::future<void> hpxfft::util::mailbox::send(
    const std::size_t locality, const std::string &name, const std::size_t phase, const std::size_t source, row_t &&row)
{
    return hpx::async<hpxfft_mailbox_deposit_action>(
        hpx::naming::get_id_from_locality_id(locality), name, phase, source, std::move(row));
}

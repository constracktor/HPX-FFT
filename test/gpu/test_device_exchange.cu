// The rows of the GPU exchange (hpxfft::util::comm_row_t, make_row) are pooled device memory without element
// initialization: the pack has to overwrite all of it. nvcc: the Thrust vectors of the rows need it.
#include "../../core/include/hpxfft/util/cuda_check.hpp"
#include "../../core/include/hpxfft/util/device_exchange.hpp"
#include "../../core/include/hpxfft/util/gpu_kernels.hpp"
#include "common_gpu.hpp"
#include <chrono>
#include <cstring>
#include <hpx/hpx_init.hpp>
#include <stdexcept>
#include <string>
#include <vector>

using hpxfft::util::comm_row_t;
using hpxfft::util::make_row;

namespace
{
// set by the entrypoint once all its checks ran
bool entrypoint_completed = false;

std::vector<double> to_host(const comm_row_t &row)
{
    std::vector<double> h(row.size());
    HPXFFT_CUDA_CHECK(
        cudaMemcpy(h.data(), thrust::raw_pointer_cast(row.data()), h.size() * sizeof(double), cudaMemcpyDeviceToHost));
    return h;
}

// bitwise: NaN payloads included
bool same_bits(const std::vector<double> &a, const std::vector<double> &b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

int entrypoint(int, char **)
{
    cudaStream_t s;
    HPXFFT_CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    // a source matrix of 9 x 11 complex values; the block packed is 9 rows x 7 columns from column 3
    constexpr std::size_t rows = 9, ld = 11, cols = 7, first = 3, count = rows * cols;
    std::vector<double2> host_src(rows * ld);
    for (std::size_t i = 0; i < host_src.size(); ++i)
    {
        host_src[i] = make_double2(1.0 + double(i), -0.25 * double(i));
    }
    std::vector<double> want;
    for (std::size_t r = 0; r < rows; ++r)
    {
        for (std::size_t c = 0; c < cols; ++c)
        {
            want.push_back(host_src[r * ld + first + c].x);
            want.push_back(host_src[r * ld + first + c].y);
        }
    }
    double2 *src = nullptr;
    HPXFFT_CUDA_CHECK(cudaMalloc(&src, host_src.size() * sizeof(double2)));
    HPXFFT_CUDA_CHECK(cudaMemcpy(src, host_src.data(), host_src.size() * sizeof(double2), cudaMemcpyHostToDevice));

    // a row full of NaN goes back to the pool; a new row of the same size usually gets the same memory back, which
    // make_row must not fill
    {
        const double *previous = nullptr;
        {
            comm_row_t poisoned = make_row(count);
            HPXFFT_CUDA_CHECK(cudaMemset(thrust::raw_pointer_cast(poisoned.data()), 0xff, 2 * count * sizeof(double)));
            HPXFFT_CUDA_CHECK(cudaDeviceSynchronize());
            previous = thrust::raw_pointer_cast(poisoned.data());
        }
        comm_row_t row = make_row(count);
        CHECK(row.size() == 2 * count);
        if (thrust::raw_pointer_cast(row.data()) == previous)
        {
            double nan_value;
            std::memset(&nan_value, 0xff, sizeof nan_value);
            CHECK(same_bits(to_host(row), std::vector<double>(2 * count, nan_value)));
        }
        else
        {
            WARN("the pool returned other memory: the no-fill check is skipped");
        }
        // the dense pack writes every element
        hpxfft::util::gpu::copy_block(src + first, ld, hpxfft::util::as_double2(row), cols, rows, cols, s);
        HPXFFT_CUDA_CHECK(cudaStreamSynchronize(s));
        CHECK(same_bits(to_host(row), want));

        // the other operations on rows still run on the device: copies, resize with a value
        comm_row_t copy(row);
        CHECK(same_bits(to_host(copy), want));
        copy.resize(2 * count + 4, 0.5);
        std::vector<double> longer = want;
        longer.insert(longer.end(), 4, 0.5);
        CHECK(same_bits(to_host(copy), longer));

        // the mailbox on this locality: the row sent is the one received (a local action: no serialization; HPX's
        // archives do not compile in nvcc translation units, the distributed tests cover the received rows)
        hpx::future<comm_row_t> incoming = hpxfft::util::mailbox::receive("test_device_exchange", 0, 0);
        hpxfft::util::mailbox::send(0, "test_device_exchange", 0, 0, std::move(row)).get();
        CHECK(same_bits(to_host(incoming.get()), want));
    }
    HPXFFT_CUDA_CHECK(cudaFree(src));
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(s));
    entrypoint_completed = true;
    return hpx::finalize();
}

// the slots of the mailbox: none is left after a receive, rows nobody receives are dropped by close (and later
// deposits for a closed exchange right away), the device_exchange closes its mailbox exchange when it is destroyed,
// and the runtime empties the mailbox when it shuts down
int mailbox_entrypoint(int, char **)
{
    namespace mailbox = hpxfft::util::mailbox;
    constexpr std::size_t count = 1000;
    // normal path
    {
        hpx::future<comm_row_t> incoming = mailbox::receive("slots/normal", 0, 0);
        CHECK(mailbox::pending_slots() == 1);
        mailbox::send(0, "slots/normal", 0, 0, make_row(count)).get();
        CHECK(incoming.get().size() == 2 * count);
        CHECK(mailbox::pending_slots() == 0);
    }
    // rows nobody receives: dropped by close, back to the pool
    {
        comm_row_t a = make_row(count), b = make_row(count);
        const double *pa = thrust::raw_pointer_cast(a.data()), *pb = thrust::raw_pointer_cast(b.data());
        mailbox::send(0, "slots/orphan", 0, 0, std::move(a)).get();
        mailbox::send(0, "slots/orphan", 1, 0, std::move(b)).get();
        CHECK(mailbox::pending_slots() == 2);
        mailbox::close("slots/orphan", false);
        CHECK(mailbox::pending_slots() == 0);
        const comm_row_t reused = make_row(count);
        const double *p = thrust::raw_pointer_cast(reused.data());
        if (p != pa && p != pb)
        {
            WARN("the pool returned other memory: the release check is skipped");
        }
        // a deposit after the close: dropped
        mailbox::send(0, "slots/orphan", 2, 0, make_row(count)).get();
        CHECK(mailbox::pending_slots() == 0);
    }
    // closed before anything arrived, as not finished: later deposits are dropped
    {
        mailbox::close("slots/late", true);
        mailbox::send(0, "slots/late", 0, 0, make_row(count)).get();
        CHECK(mailbox::pending_slots() == 0);
    }
    // a receive still waiting when its exchange is closed: broken promise, no slot left
    {
        hpx::future<comm_row_t> waiting = mailbox::receive("slots/waiting", 0, 0);
        mailbox::close("slots/waiting", false);
        bool threw = false;
        try
        {
            waiting.get();
        }
        catch (const std::exception &)
        {
            threw = true;
        }
        CHECK(threw);
        CHECK(mailbox::pending_slots() == 0);
    }
    // a mailbox exchange closes its slots when it is destroyed (a row of a transform that never ran)
    {
        hpxfft::util::device_exchange ex;
        ex.initialize("slots/exchange", 1, 0, 0, "mailbox");
        mailbox::send(0, "slots/exchange", 0, 0, make_row(count)).get();
        CHECK(mailbox::pending_slots() == 1);
    }
    CHECK(mailbox::pending_slots() == 0);
    // failure marker of source 1: its receives without a row throw (the waiting one and later ones), a row that
    // arrived before the marker is still received
    {
        mailbox::send(0, "slots/failed", 0, 1, make_row(count)).get();
        hpx::future<comm_row_t> waiting = mailbox::receive("slots/failed", 1, 1);
        mailbox::fail(0, "slots/failed", 1, "boom");
        auto message_of = [](hpx::future<comm_row_t> f)
        {
            try
            {
                f.get();
            }
            catch (const std::runtime_error &e)
            {
                return std::string(e.what());
            }
            return std::string("no exception");
        };
        const std::string what = message_of(std::move(waiting));
        CHECK(what.find("boom") != std::string::npos);
        CHECK(what.find("locality 0") != std::string::npos);
        CHECK(message_of(mailbox::receive("slots/failed", 2, 1)).find("boom") != std::string::npos);
        CHECK(mailbox::receive("slots/failed", 0, 1).get().size() == 2 * count);
        // the marker
        CHECK(mailbox::pending_slots() == 1);
        mailbox::close("slots/failed", true);
        CHECK(mailbox::pending_slots() == 0);
    }
    // epochs: every transform after the first one on an exchange gets tags of its own; begin reopens it and refuses
    // to start before the previous transform finished or after a failure
    {
        constexpr std::size_t k = hpxfft::util::device_exchange::max_phases;
        hpxfft::util::device_exchange ex;
        ex.initialize("slots/epochs", 1, 0, 0, "mailbox");
        CHECK(ex.tag(1) == 1);
        ex.begin();
        CHECK(ex.tag(0) == 0);
        CHECK(ex.tag(1) == 1);
        CHECK_THROWS_AS(ex.begin(), std::logic_error);
        ex.finish();
        ex.begin();
        CHECK(ex.tag(0) == k);
        CHECK(ex.tag(1) == k + 1);
        CHECK_THROWS_AS(ex.tag(k), std::logic_error);
        ex.finish();
        ex.begin();
        CHECK(ex.tag(1) == 2 * k + 1);
        try
        {
            throw std::runtime_error("transform failed");
        }
        catch (...)
        {
            ex.fail();
        }
        CHECK_THROWS_AS(ex.begin(), std::logic_error);
        // a new initialize starts over
        ex.initialize("slots/epochs2", 1, 0, 0, "mailbox");
        ex.begin();
        CHECK(ex.tag(1) == 1);
        ex.finish();
        // rows of the same phase in two transforms are kept apart by their tags
        mailbox::send(0, "slots/epochs2", ex.tag(0) + k, 0, make_row(count)).get();
        mailbox::send(0, "slots/epochs2", ex.tag(0), 0, make_row(count / 2)).get();
        CHECK(mailbox::receive("slots/epochs2", ex.tag(0), 0).get().size() == count);
        ex.begin();
        CHECK(mailbox::receive("slots/epochs2", ex.tag(0), 0).get().size() == 2 * count);
        ex.finish();
    }
    CHECK(mailbox::pending_slots() == 0);
    // a failure after finish (e.g. after the exchanges of a device-resident transform): the markers still go out, so
    // a peer that completed the transform fails its next one instead of waiting for this site; the rows this site
    // sent in the finished transform are still received
    {
        constexpr std::size_t k = hpxfft::util::device_exchange::max_phases;
        hpxfft::util::device_exchange ex;
        // site 1 of two sites that both live on this locality: the markers of site 1 go to site 0, this locality
        ex.initialize("slots/after_finish", 2, 1, 0, "mailbox", { 0, 0 });
        ex.begin();
        mailbox::send(0, "slots/after_finish", ex.tag(0), 1, make_row(count)).get();
        ex.finish();
        try
        {
            throw std::runtime_error("failed after finish");
        }
        catch (...)
        {
            ex.fail();
        }
        CHECK(mailbox::receive("slots/after_finish", 0, 1).get().size() == 2 * count);
        // the receive of the next transform of site 0 (bounded wait: without the marker it would wait forever)
        hpx::future<comm_row_t> next = mailbox::receive("slots/after_finish", k, 1);
        const bool told = next.wait_for(std::chrono::seconds(10)) == hpx::future_status::ready;
        CHECK(told);
        if (told)
        {
            std::string what = "no exception";
            try
            {
                next.get();
            }
            catch (const std::runtime_error &e)
            {
                what = e.what();
            }
            CHECK(what.find("failed after finish") != std::string::npos);
        }
        CHECK_THROWS_AS(ex.begin(), std::logic_error);
    }
    CHECK(mailbox::pending_slots() == 0);
    // left for the shutdown of the runtime
    mailbox::send(0, "slots/shutdown", 0, 0, make_row(count)).get();
    CHECK(mailbox::pending_slots() == 1);
    entrypoint_completed = true;
    return hpx::finalize();
}
}  // namespace

TEST_CASE("gpu mailbox leaves no slot behind", "[gpu][exchange]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    entrypoint_completed = false;
    REQUIRE(hpx::init(&mailbox_entrypoint, 0, nullptr) == 0);
    REQUIRE(entrypoint_completed);
    // emptied by the shutdown function of the runtime
    REQUIRE(hpxfft::util::mailbox::pending_slots() == 0);
}

TEST_CASE("gpu exchange rows are not initialized and fully overwritten by the pack", "[gpu][exchange]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    entrypoint_completed = false;
    REQUIRE(hpx::init(&entrypoint, 0, nullptr) == 0);
    REQUIRE(entrypoint_completed);
}

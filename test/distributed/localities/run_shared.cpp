#include "common.hpp"

namespace dist_test
{
namespace
{
// with --call_twice: the second transform (`second`, the other entry point for par / seq) must throw, and a new
// initialize must allow a transform again; `out` is then the result of that transform. With --expect_throw only
// initialize runs, its rejection is reported and the result is empty (nothing to compare).
template <typename Fft, typename Make, typename First, typename Second, typename Vec>
std::optional<second_call>
run_shared_variant(const params &p, std::size_t n, Make &&make, First &&first, Second &&second, Vec &out)
{
    if (p.expect_throw)
    {
        bool initialized = true;
        try
        {
            Fft f;
            f.initialize(make(), "estimate", n);
        }
        catch (const std::exception &e)
        {
            g_error = e.what();
            initialized = false;
        }
        report_rejection(p, 0, initialized);
        return std::nullopt;
    }
    Fft f;
    f.initialize(make(), "estimate", n);
    out = first(f);
    second_call again = call_again(p, [&] { return second(f); });
    if (p.call_twice)
    {
        f.initialize(make(), "estimate", n);
        out = second(f);
    }
    return again;
}
}  // namespace

// shared memory 3D variants (single locality, natural layout); --run picks the variant
void run_shared(const params &p)
{
    const std::size_t dcz = p.nz / 2 + 1;
    auto make = [&]
    {
        hpxfft::fft3D::distributed::vector_3d v(p.nx, p.ny, 2 * dcz);
        for (std::size_t i = 0; i < p.nx; ++i)
        {
            for (std::size_t j = 0; j < p.ny; ++j)
            {
                for (std::size_t k = 0; k < 2 * dcz; ++k)
                {
                    v(i, j, k) = k < p.nz ? reference::input_value(i, j, k) : kPad;
                }
            }
        }
        return v;
    };
    auto r2c = [](auto &f) { return f.fft_3d_r2c(); };
    auto par = [](auto &f) { return f.fft_3d_r2c_par(); };
    auto seq = [](auto &f) { return f.fft_3d_r2c_seq(); };
    hpxfft::fft3D::distributed::vector_3d out;
    // size passed to initialize: the true size unless --size_arg is given
    const std::size_t n = p.size_arg >= 0 ? std::size_t(p.size_arg) : p.nz;
    std::optional<second_call> again;
    if (p.run == "naive")
    {
        again = run_shared_variant<hpxfft::fft3D::shared::naive>(p, n, make, r2c, r2c, out);
    }
    else if (p.run == "sync")
    {
        again = run_shared_variant<hpxfft::fft3D::shared::sync>(p, n, make, r2c, r2c, out);
    }
    else if (p.run == "par")
    {
        again = run_shared_variant<hpxfft::fft3D::shared::loop>(p, n, make, par, seq, out);
    }
    else if (p.run == "seq")
    {
        again = run_shared_variant<hpxfft::fft3D::shared::loop>(p, n, make, seq, par, out);
    }
    else
    {
        throw std::invalid_argument("unknown shared variant " + p.run);
    }
    if (!again)
    {
        return;  // --expect_throw: the rejection is reported
    }
    reference::rfft3 ref(p.nx, p.ny, p.nz);
    double scale = 0.0;
    for (auto &c : ref.v)
    {
        scale = std::max(scale, std::abs(c));
    }
    std::string what;
    const bool ok =
        compare_block(out, p.nx, p.ny, dcz, scale, [&](auto i, auto j, auto k) { return ref.at(i, j, k); }, what);
    report(p, 0, ok && again->ok, what + again->what);
}

namespace
{
// the shared agas component behind the interface of the other shared 2D classes (even and odd ny); it lives in the
// same program as the distributed agas component
struct shared_agas_adapter
{
    hpxfft::fft2D::shared::agas f;

    void initialize(hpxfft::fft2D::shared::vector_2d v, const std::string &plan, std::size_t ny)
    {
        f.initialize(std::move(v), plan, ny).get();
    }

    hpxfft::fft2D::shared::vector_2d fft_2d_r2c() { return f.fft_2d_r2c().get(); }
};
}  // namespace

// shared memory 2D variants (single locality); --run picks the variant
void run_shared_2d(const params &p)
{
    const std::size_t dcy = p.ny / 2 + 1;
    auto make = [&]
    {
        hpxfft::fft2D::distributed::vector_2d v(p.nx, 2 * dcy);
        for (std::size_t i = 0; i < p.nx; ++i)
        {
            for (std::size_t j = 0; j < 2 * dcy; ++j)
            {
                v(i, j) = j < p.ny ? reference::input_value(i, j, 0) : kPad;
            }
        }
        return v;
    };
    auto r2c = [](auto &f) { return f.fft_2d_r2c(); };
    auto par = [](auto &f) { return f.fft_2d_r2c_par(); };
    auto seq = [](auto &f) { return f.fft_2d_r2c_seq(); };
    hpxfft::fft2D::distributed::vector_2d out;
    // size passed to initialize: the true size unless --size_arg is given
    const std::size_t n = p.size_arg >= 0 ? std::size_t(p.size_arg) : p.ny;
    std::optional<second_call> again;
    if (p.run == "naive")
    {
        again = run_shared_variant<hpxfft::fft2D::shared::naive>(p, n, make, r2c, r2c, out);
    }
    else if (p.run == "sync")
    {
        again = run_shared_variant<hpxfft::fft2D::shared::sync>(p, n, make, r2c, r2c, out);
    }
    else if (p.run == "opt")
    {
        again = run_shared_variant<hpxfft::fft2D::shared::opt>(p, n, make, r2c, r2c, out);
    }
    else if (p.run == "agas")
    {
        again = run_shared_variant<shared_agas_adapter>(p, n, make, r2c, r2c, out);
    }
    else if (p.run == "par")
    {
        again = run_shared_variant<hpxfft::fft2D::shared::loop>(p, n, make, par, seq, out);
    }
    else if (p.run == "seq")
    {
        again = run_shared_variant<hpxfft::fft2D::shared::loop>(p, n, make, seq, par, out);
    }
    else
    {
        throw std::invalid_argument("unknown shared variant " + p.run);
    }
    if (!again)
    {
        return;  // --expect_throw: the rejection is reported
    }
    reference::rfft2 ref(p.nx, p.ny);
    double scale = 0.0;
    for (auto &c : ref.v)
    {
        scale = std::max(scale, std::abs(c));
    }
    double worst = 0.0;
    std::string what;
    bool ok = out.n_row() == p.nx && out.n_col() == 2 * dcy;
    if (ok)
    {
        for (std::size_t i = 0; i < p.nx; ++i)
        {
            for (std::size_t j = 0; j < dcy; ++j)
            {
                worst = worse(worst, std::abs(reference::cplx(out(i, 2 * j), out(i, 2 * j + 1)) - ref.at(i, j)));
            }
        }
        what = "max_rel_err=" + std::to_string(worst / scale);
        ok = worst / scale < 1e-10;
    }
    else
    {
        what = "shape mismatch";
    }
    report(p, 0, ok && again->ok, what + again->what);
}

namespace
{
// compare the natural-order result (rows x0 .. x0 + rows, all dcy frequencies) of a 2D agas variant with the reference
void check_agas_2d(const params &p,
                   std::size_t me,
                   std::size_t x0,
                   std::size_t nxl,
                   hpxfft::fft2D::distributed::vector_2d &out,
                   const second_call &again)
{
    const std::size_t dcy = p.ny / 2 + 1;
    reference::rfft2 ref(p.nx, p.ny);
    double scale = 0.0;
    for (auto &c : ref.v)
    {
        scale = std::max(scale, std::abs(c));
    }
    if (out.n_row() != nxl || out.n_col() != 2 * dcy)
    {
        report(p, me, false, "shape " + std::to_string(out.n_row()) + "x" + std::to_string(out.n_col()));
        return;
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < out.n_row(); ++i)
    {
        for (std::size_t j = 0; j < dcy; ++j)
        {
            worst = worse(worst, std::abs(reference::cplx(out(i, 2 * j), out(i, 2 * j + 1)) - ref.at(x0 + i, j)));
        }
    }
    report(p, me, worst / scale < 1e-10 && again.ok, "max_rel_err=" + std::to_string(worst / scale) + again.what);
}
}  // namespace

// 2D distributed agas component: ny must be even (the component derives ny from the row length)
void run_agas_2d(const params &p)
{
    const std::size_t me = hpx::get_locality_id();
    const std::size_t nl = hpx::get_num_localities(hpx::launch::sync);
    const std::size_t dcy = p.ny / 2 + 1;
    require_divisible(p.nx, nl, "nx");
    const std::size_t nxl = p.nx / nl;
    hpxfft::fft2D::distributed::vector_2d v(nxl, 2 * dcy);
    for (std::size_t i = 0; i < nxl; ++i)
    {
        for (std::size_t j = 0; j < 2 * dcy; ++j)
        {
            v(i, j) = j < p.ny ? reference::input_value(me * nxl + i, j, 0) : kPad;
        }
    }
    hpxfft::fft2D::distributed::agas f;
    bool initialized = true;
    try
    {
        f.initialize(std::move(v), p.run, "estimate").get();
    }
    catch (const std::exception &e)
    {
        g_error = e.what();
        initialized = false;
    }
    if (p.expect_throw)
    {
        report_rejection(p, me, initialized);
        return;
    }
    hpx::distributed::barrier(barrier_name("test_init")).wait();
    hpxfft::fft2D::distributed::vector_2d out = f.fft_2d_r2c().get();
    const second_call again = call_again(p, [&] { return f.fft_2d_r2c().get(); });
    check_agas_2d(p, me, me * nxl, nxl, out, again);
}

}  // namespace dist_test

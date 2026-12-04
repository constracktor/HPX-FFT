#include "common.hpp"

namespace dist_test
{
void run_3d(const params &p, bool pencil)
{
    const std::size_t me = hpx::get_locality_id();
    const std::size_t nl = hpx::get_num_localities(hpx::launch::sync);
    const std::size_t P = pencil ? static_cast<std::size_t>(std::sqrt(double(nl)) + 0.5) : 1;
    const std::size_t dcz = p.nz / 2 + 1;
    require_divisible(p.nx, pencil ? P : nl, "nx");
    if (pencil)
    {
        require_divisible(p.ny, P, "ny");
    }
    // input block
    std::size_t nxl, nyl, x0, y0;
    if (pencil)
    {
        nxl = p.nx / P + (p.uneven_x && me == 0 ? 1 : 0);
        nyl = p.ny / P;
        x0 = (me / P) * nxl;
        y0 = (me % P) * nyl;
    }
    else
    {
        nxl = p.nx / nl + (p.uneven_x && me == 0 ? 1 : 0);
        nyl = p.ny;
        x0 = me * (p.nx / nl);
        y0 = 0;
    }
    hpxfft::fft3D::distributed::vector_3d v(nxl, nyl, 2 * dcz);
    for (std::size_t i = 0; i < nxl; ++i)
    {
        for (std::size_t j = 0; j < nyl; ++j)
        {
            for (std::size_t k = 0; k < 2 * dcz; ++k)
            {
                v(i, j, k) = k < p.nz ? reference::input_value(x0 + i, y0 + j, k) : kPad;
            }
        }
    }

    // construct only the decomposition under test: a default constructed object that is never initialized must not be
    // destroyed
    std::optional<hpxfft::fft3D::distributed::loop::slab> slab;
    std::optional<hpxfft::fft3D::distributed::loop::pencil> pen;
    bool initialized;
    if (pencil)
    {
        initialized = initialize_3d(pen.emplace(), std::move(v), p);
    }
    else
    {
        initialized = initialize_3d(slab.emplace(), std::move(v), p);
    }

    if (p.expect_throw)
    {
        report_rejection(p, me, initialized);
        return;
    }
    if (!initialized)
    {
        report(p, me, false, "initialize threw");
        return;
    }
    hpx::distributed::barrier(barrier_name("test_init")).wait();
    // with --late_setter: the other setting after initialize makes the transform throw std::logic_error (a local check,
    // before any communication) and the object stays usable once the setting is restored
    second_call late;
    if (p.late_setter)
    {
        auto set = [&](bool t)
        {
            if (pencil)
            {
                pen->set_transposed_output(t);
            }
            else
            {
                slab->set_transposed_output(t);
            }
        };
        set(!p.transposed);
        try
        {
            pencil ? pen->fft_3d_r2c() : slab->fft_3d_r2c();
            late.ok = false;
            late.what = " late_setter=accepted";
        }
        catch (const std::logic_error &e)
        {
            late.ok = std::string(e.what()).find("set_transposed_output") != std::string::npos;
            late.what = std::string(" late_setter=") + (late.ok ? "rejected" : std::string("wrong_error: ") + e.what());
        }
        set(p.transposed);
    }
    hpxfft::fft3D::distributed::vector_3d out = pencil ? pen->fft_3d_r2c() : slab->fft_3d_r2c();
    const second_call again = call_again(p, [&] { return pencil ? pen->fft_3d_r2c() : slab->fft_3d_r2c(); });

    reference::rfft3 ref(p.nx, p.ny, p.nz);
    double scale = 0.0;
    for (auto &c : ref.v)
    {
        scale = std::max(scale, std::abs(c));
    }
    std::string what;
    bool ok;
    if (!p.transposed && !pencil)
    {
        const std::size_t xl = p.nx / nl;
        ok = compare_block(
            out, xl, p.ny, dcz, scale, [&](auto i, auto j, auto k) { return ref.at(me * xl + i, j, k); }, what);
    }
    else if (!p.transposed)
    {
        ok = compare_block(
            out, nxl, nyl, dcz, scale, [&](auto i, auto j, auto k) { return ref.at(x0 + i, y0 + j, k); }, what);
    }
    else if (!pencil)
    {
        // y rows of this locality: blocks of ny / L, the first ny % L localities hold one more
        const auto yo = hpxfft::util::block_offsets(p.ny, nl);
        ok = compare_block(
            out,
            yo[me + 1] - yo[me],
            dcz,
            p.nx,
            scale,
            [&](auto i, auto j, auto k) { return ref.at(k, yo[me] + i, j); },
            what);
    }
    else
    {
        // z frequencies of this locality: blocks of dcz / P, the first dcz % P positions hold one more
        const auto zo = hpxfft::util::block_offsets(dcz, P);
        const std::size_t pz = me % P;
        // y rows of this locality: the block of its position in x direction
        const std::size_t y0_out = pen->local_y_offset();
        ok = compare_block(
            out,
            pen->local_y_count(),
            zo[pz + 1] - zo[pz],
            p.nx,
            scale,
            [&](auto i, auto j, auto k) { return ref.at(k, y0_out + i, zo[pz] + j); },
            what);
    }
    report(p, me, ok && again.ok && late.ok, what + again.what + late.what);
}

}  // namespace dist_test

#include "common.hpp"

namespace dist_test
{
// build the input block of this locality and initialize the 2D loop; false if initialize threw (message in g_error)
bool initialize_2d(hpxfft::fft2D::distributed::loop &f, const params &p)
{
    const std::size_t me = hpx::get_locality_id();
    const std::size_t nl = hpx::get_num_localities(hpx::launch::sync);
    const std::size_t dcy = p.ny / 2 + 1;
    require_divisible(p.nx, nl, "nx");
    const std::size_t nxl = p.nx / nl + (p.uneven_x && me == 0 ? 1 : 0);
    const std::size_t x0 = me * (p.nx / nl);
    hpxfft::fft2D::distributed::vector_2d v(nxl, 2 * dcy);
    for (std::size_t i = 0; i < nxl; ++i)
    {
        for (std::size_t j = 0; j < 2 * dcy; ++j)
        {
            v(i, j) = j < p.ny ? reference::input_value(x0 + i, j, 0) : kPad;
        }
    }

    f.set_transposed_output(p.transposed);
    f.set_hierarchical_parameters(2, 0);
    try
    {
        f.initialize(std::move(v), p.run, "estimate", p.size_arg >= 0 ? std::size_t(p.size_arg) : p.ny);
    }
    catch (const std::exception &e)
    {
        g_error = e.what();
        return false;
    }
    return true;
}

// compare the result of the 2D loop with the reference
void check_2d(const params &p, hpxfft::fft2D::distributed::vector_2d &out, const second_call &again)
{
    const std::size_t me = hpx::get_locality_id();
    const std::size_t nl = hpx::get_num_localities(hpx::launch::sync);
    const std::size_t dcy = p.ny / 2 + 1;
    reference::rfft2 ref(p.nx, p.ny);
    double scale = 0.0;
    for (auto &c : ref.v)
    {
        scale = std::max(scale, std::abs(c));
    }
    // natural: rows of this locality, all dcy frequencies; transposed: (y_local, x) with y distributed
    // transposed: the y frequencies are split into blocks of dcy / L, the first dcy % L localities hold one more
    const auto yo = hpxfft::util::block_offsets(dcy, nl);
    const std::size_t rows = p.transposed ? yo[me + 1] - yo[me] : p.nx / nl;
    const std::size_t cols = p.transposed ? p.nx : dcy;
    std::string what;
    bool ok = true;
    if (out.n_row() != rows || out.n_col() != 2 * cols)
    {
        ok = false;
        what = "shape " + std::to_string(out.n_row()) + "x" + std::to_string(out.n_col()) + " expected "
               + std::to_string(rows) + "x" + std::to_string(2 * cols);
    }
    else
    {
        double worst = 0.0;
        for (std::size_t i = 0; i < rows; ++i)
        {
            for (std::size_t j = 0; j < cols; ++j)
            {
                const reference::cplx e = p.transposed ? ref.at(j, yo[me] + i) : ref.at(me * rows + i, j);
                worst = worse(worst, std::abs(reference::cplx(out(i, 2 * j), out(i, 2 * j + 1)) - e));
            }
        }
        what = "max_rel_err=" + std::to_string(worst / scale);
        ok = worst / scale < 1e-10;
    }
    report(p, me, ok && again.ok, what + again.what);
}

void run_2d(const params &p)
{
    const std::size_t me = hpx::get_locality_id();
    hpxfft::fft2D::distributed::loop f;
    const bool initialized = initialize_2d(f, p);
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
    auto out = f.fft_2d_r2c();
    const second_call again = call_again(p, [&] { return f.fft_2d_r2c(); });
    check_2d(p, out, again);
}

}  // namespace dist_test

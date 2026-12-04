#include "common.hpp"

namespace dist_test
{
namespace
{
// helpers of the shared classes: write_plans_to_file (also the error path) and get_measurement
template <typename Fft>
bool plans_file_ok(Fft &f, const std::string &path)
{
    std::remove(path.c_str());
    f.write_plans_to_file(path);
    std::FILE *file = std::fopen(path.c_str(), "r");
    const bool written = file != nullptr && std::fgetc(file) != EOF;
    if (file)
    {
        std::fclose(file);
    }
    std::remove(path.c_str());
    bool threw = false;
    try
    {
        f.write_plans_to_file("/nonexistent_dir_for_hpxfft_test/plans.txt");
    }
    catch (const std::runtime_error &)
    {
        threw = true;
    }
    return written && threw;
}
}  // namespace

void run_helpers(const params &p)
{
    const std::size_t dcz = p.nz / 2 + 1;
    const std::size_t dcy = p.ny / 2 + 1;
    auto make3 = [&]
    {
        hpxfft::fft3D::distributed::vector_3d v(p.nx, p.ny, 2 * dcz);
        for (std::size_t i = 0; i < p.nx; ++i)
        {
            for (std::size_t j = 0; j < p.ny; ++j)
            {
                for (std::size_t k = 0; k < p.nz; ++k)
                {
                    v(i, j, k) = reference::input_value(i, j, k);
                }
            }
        }
        return v;
    };
    auto make2 = [&]
    {
        hpxfft::fft2D::distributed::vector_2d v(p.nx, 2 * dcy);
        for (std::size_t i = 0; i < p.nx; ++i)
        {
            for (std::size_t j = 0; j < p.ny; ++j)
            {
                v(i, j) = reference::input_value(i, j, 0);
            }
        }
        return v;
    };
    const std::string path = "hpxfft_plans_test.txt";
    bool ok = true;
    {
        hpxfft::fft3D::shared::loop f;
        f.initialize(make3(), "estimate", p.nz);
        f.fft_3d_r2c_par();
        ok = plans_file_ok(f, path) && ok;
    }
    {
        hpxfft::fft3D::shared::naive f;
        f.initialize(make3(), "estimate", p.nz);
        f.fft_3d_r2c();
        ok = plans_file_ok(f, path) && f.get_measurement("total") > 0.0 && ok;
    }
    {
        hpxfft::fft3D::shared::sync f;
        f.initialize(make3(), "estimate", p.nz);
        f.fft_3d_r2c();
        ok = plans_file_ok(f, path) && ok;
    }
    {
        hpxfft::fft2D::shared::loop f;
        f.initialize(make2(), "estimate", p.ny);
        f.fft_2d_r2c_par();
        ok = plans_file_ok(f, path) && f.get_measurement("total") > 0.0 && ok;
    }
    {
        hpxfft::fft2D::shared::naive f;
        f.initialize(make2(), "estimate", p.ny);
        f.fft_2d_r2c();
        ok = f.get_measurement("total") > 0.0 && ok;
    }
    {
        hpxfft::fft2D::shared::sync f;
        f.initialize(make2(), "estimate", p.ny);
        f.fft_2d_r2c();
        ok = f.get_measurement("total") > 0.0 && ok;
    }
    {
        hpxfft::fft2D::shared::opt f;
        f.initialize(make2(), "estimate", p.ny);
        f.fft_2d_r2c();
        ok = f.get_measurement("total") > 0.0 && ok;
    }
    report(p, 0, ok, "helpers");
}

// several objects in one process: their communicators must not collide. A slab is run and destroyed, then a second
// slab with another run flag, then a slab while a 2D loop is alive (initialized before and run after it). Prints one
// line per locality.
void run_reuse(const params &p)
{
    const std::size_t me = hpx::get_locality_id();
    params slab_p = p;
    slab_p.mode = "slab";
    params loop_p = p;
    loop_p.mode = "2d";
    loop_p.nz = 0;
    std::string steps;
    const int failed_before = g_failed;
    g_failed = 0;
    g_steps = &steps;
    try
    {
        slab_p.run = "scatter";
        run_3d(slab_p, false);
        slab_p.run = "all_to_all";
        run_3d(slab_p, false);

        hpxfft::fft2D::distributed::loop f;
        loop_p.run = "scatter";
        if (!initialize_2d(f, loop_p))
        {
            report(loop_p, me, false, "initialize threw: " + g_error);
        }
        else
        {
            slab_p.run = "scatter";
            run_3d(slab_p, false);
            hpx::distributed::barrier(barrier_name("test_reuse")).wait();
            auto out = f.fft_2d_r2c();
            check_2d(loop_p, out);
        }
    }
    catch (const std::exception &e)
    {
        report(p, me, false, std::string("exception: ") + e.what());
    }
    g_steps = nullptr;
    const bool ok = g_failed == 0;
    g_failed = failed_before;
    report(p, me, ok, steps);
}

// wisdom: every locality plans a c2c FFT of size nx with measure and exports to the same file at the same time; the
// atomic rename must leave a complete file that every locality can import and plan from with FFTW_WISDOM_ONLY
void run_wisdom(const params &p)
{
    const std::size_t me = hpx::get_locality_id();
    const auto dir = std::filesystem::temp_directory_path() / "hpxfft_dist_wisdom_test";
    const std::string file = (dir / "wisdom.txt").string();
    if (me == 0)
    {
        std::filesystem::remove_all(dir);
    }
    hpx::distributed::barrier("wisdom_clean").wait();
    const int n = static_cast<int>(p.nx);
    fftw_complex *buf = fftw_alloc_complex(p.nx);
    {
        hpxfft::util::fftw_adapter::c2c_1d adapter;
        adapter.plan(n, "measure", buf, buf, hpxfft::util::fftw_adapter::direction::forward);
        hpxfft::util::export_wisdom(file);
    }
    hpx::distributed::barrier("wisdom_export").wait();
    fftw_forget_wisdom();
    const bool imported = hpxfft::util::import_wisdom(file);
    fftw_plan plan = fftw_plan_dft_1d(n, buf, buf, FFTW_FORWARD, FFTW_MEASURE | FFTW_WISDOM_ONLY);
    const bool ok = imported && plan != nullptr;
    fftw_destroy_plan(plan);
    fftw_free(buf);
    hpx::distributed::barrier("wisdom_import").wait();
    std::size_t leftovers = 0;
    for ([[maybe_unused]] const auto &entry : std::filesystem::directory_iterator(dir))
    {
        ++leftovers;
    }
    hpx::distributed::barrier("wisdom_count").wait();
    if (me == 0)
    {
        std::filesystem::remove_all(dir);
    }
    report(p,
           me,
           ok && leftovers == 1,
           "imported=" + std::to_string(imported) + " wisdom_only_plan=" + std::to_string(plan != nullptr)
               + " files=" + std::to_string(leftovers));
}

// check_equal_local_shape called directly: equal shapes pass, and a difference on any single locality (first, middle,
// last; in any dimension, in the rank, in the order of the dimensions) is rejected on EVERY locality, and the next
// call with equal shapes works again. On one locality nothing is ever rejected.
void run_shape(const params &p)
{
    using shape_t = std::vector<std::uint64_t>;
    const std::size_t me = hpx::get_locality_id();
    const std::size_t nl = hpx::get_num_localities(hpx::launch::sync);
    std::size_t checks = 0;
    std::string wrong;
    auto expect = [&](const std::string &name, const shape_t &shape, bool rejected)
    {
        ++checks;
        bool threw = false;
        try
        {
            hpxfft::util::check_equal_local_shape(shape);
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        if (threw != (rejected && nl > 1))
        {
            wrong += " " + name;
        }
    };
    const shape_t base{ 4, 5, 6 };
    expect("equal", base, false);
    expect("equal_2d", { 7, 3 }, false);
    for (std::size_t dim = 0; dim < 3; ++dim)
    {
        shape_t last = base;
        if (me == nl - 1)
        {
            ++last[dim];
        }
        expect("last_dim" + std::to_string(dim), last, true);
        shape_t first = base;
        if (me == 0)
        {
            first[dim] += 2;
        }
        expect("first_dim" + std::to_string(dim), first, true);
    }
    shape_t middle = base;
    if (nl > 2 && me == 1)
    {
        middle[1] = 7;
    }
    expect("middle", middle, nl > 2);
    expect("rank", me == nl - 1 ? shape_t{ 4, 5 } : base, true);
    expect("order", me == nl - 1 ? shape_t{ 6, 5, 4 } : base, true);
    expect("all_different", { me, 5, 6 }, true);
    expect("equal_again", base, false);
    report(p, me, wrong.empty(), "checks=" + std::to_string(checks) + (wrong.empty() ? "" : " wrong:" + wrong));
}

}  // namespace dist_test

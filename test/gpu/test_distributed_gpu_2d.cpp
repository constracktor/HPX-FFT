// Distributed 2D GPU FFT correctness test: one case per process invocation, on several localities (see
// run_gpu_localities.sh). Every locality builds its block of a deterministic random input, runs the GPU FFT and
// compares its output block with a naive DFT reference. Prints one PASS or FAIL line per locality.
#include "../../core/include/hpxfft/2D/distributed/loop_gpu.hpp"
#include "../../core/include/hpxfft/util/blocks.hpp"
#include "../../core/include/hpxfft/util/fault_injection.hpp"
#include "../common/reference_dft.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/program_options.hpp>
#include <optional>
#include <stdexcept>
#include <string>

namespace
{
constexpr double kPad = 1.0e6;

int hpx_main(hpx::program_options::variables_map &vm)
{
    const std::size_t nx = vm["nx"].as<std::size_t>(), ny = vm["ny"].as<std::size_t>();
    const std::string run = vm["run"].as<std::string>();
    const bool transposed = vm["transposed"].as<bool>();
    const bool expect_throw = vm["expect_throw"].as<bool>();
    const std::string expect_what = vm["expect_what"].as<std::string>();
    const long fail_locality = vm["fail_locality"].as<long>();
    const std::size_t repeat = vm["repeat"].as<std::size_t>();
    const std::size_t me = hpx::get_locality_id();
    const std::size_t nl = hpx::get_num_localities(hpx::launch::sync);
    const std::size_t dcy = ny / 2 + 1;
    bool ok = true;
    std::string what;
    try
    {
        int ndev = 0;
        cudaGetDeviceCount(&ndev);
        // --high_device: the devices counted from the last one (with several visible devices, not the device 0
        // that is current on the worker threads at first)
        const int local = ndev > 0 ? static_cast<int>(me % ndev) : 0;
        const int device = vm["high_device"].as<bool>() ? ndev - 1 - local : local;
        const std::size_t nxl = nx / nl, x0 = me * nxl;
        // --odd_row: one more value per row (an odd row length is not a whole number of complex values)
        const std::size_t n_col = vm["odd_row"].as<bool>() ? 2 * dcy + 1 : 2 * dcy;
        hpxfft::fft2D::distributed::loop_gpu::vector_2d v(nxl, n_col);
        for (std::size_t i = 0; i < nxl; ++i)
        {
            for (std::size_t j = 0; j < n_col; ++j)
            {
                v(i, j) = j < ny ? reference::input_value(x0 + i, j, 0) : kPad;
            }
        }
        // --overlap: another object, initialized before f and destroyed before the transform of f (it must not take
        // the polling of the CUDA events away from f)
        std::optional<hpxfft::fft2D::distributed::loop_gpu> earlier;
        if (vm["overlap"].as<bool>())
        {
            earlier.emplace();
            earlier->initialize(v, run, "estimate", ny, device);
        }
        hpxfft::fft2D::distributed::loop_gpu f;
        f.set_transposed_output(transposed);
        f.set_synchronize_after_upload(vm["sync"].as<bool>());
        // a rejection is a std::invalid_argument (with --expect_what in its message); any other exception (e.g. a
        // CUDA failure) is not the expected rejection
        bool initialized = true, rejected = false;
        try
        {
            f.initialize(std::move(v), run, "estimate", ny, device);
        }
        catch (const std::invalid_argument &e)
        {
            initialized = false;
            what = std::string("rejected: ") + e.what();
            rejected = what.find(expect_what) != std::string::npos;
        }
        catch (const std::exception &e)
        {
            initialized = false;
            what = std::string("unexpected exception: ") + e.what();
        }
        earlier.reset();
        if (expect_throw)
        {
            ok = rejected;
        }
        else if (!initialized)
        {
            ok = false;
        }
        else if (fail_locality >= 0)
        {
            // the exchange of locality fail_locality fails before it sends: every locality must stop with an error
            // that names the injected failure (the peers through the failure markers) instead of waiting for its rows
            if (static_cast<long>(me) == fail_locality)
            {
                hpxfft::util::testing::inject_exchange_failure();
            }
            try
            {
                f.fft_2d_r2c();
                ok = false;
                what = "no exception";
            }
            catch (const std::runtime_error &e)
            {
                what = std::string("failed: ") + e.what();
                ok = what.find("injected exchange failure") != std::string::npos;
            }
        }
        else
        {
            auto out = f.fft_2d_r2c();
            reference::rfft2 ref(nx, ny);
            double scale = 0.0;
            for (auto &c : ref.v)
            {
                scale = std::max(scale, std::abs(c));
            }
            const auto yo = hpxfft::util::block_offsets(dcy, nl);
            const std::size_t rows = transposed ? yo[me + 1] - yo[me] : nxl;
            const std::size_t cols = transposed ? nx : dcy;
            // relative to the largest value of the reference
            auto max_error = [&](const hpxfft::fft2D::distributed::loop_gpu::vector_2d &result)
            {
                if (result.n_row() != rows || result.n_col() != 2 * cols)
                {
                    return 1.0;
                }
                double worst = 0.0;
                for (std::size_t i = 0; i < rows; ++i)
                {
                    for (std::size_t j = 0; j < cols; ++j)
                    {
                        const reference::cplx e = transposed ? ref.at(j, yo[me] + i) : ref.at(me * rows + i, j);
                        worst = std::max(worst, std::abs(reference::cplx(result(i, 2 * j), result(i, 2 * j + 1)) - e));
                    }
                }
                return worst / scale;
            };
            if (out.n_row() != rows || out.n_col() != 2 * cols || f.local_y_count() != yo[me + 1] - yo[me]
                || f.local_y_offset() != yo[me])
            {
                ok = false;
                what = "wrong shape " + std::to_string(out.n_row()) + "x" + std::to_string(out.n_col());
            }
            else
            {
                const double err = max_error(out);
                what = "max_rel_err=" + std::to_string(err);
                ok = err < 1e-10;
                for (const char *key : { "total", "sync", "h2d", "d2h", "first_comm", "first_fftw", "second_fftw" })
                {
                    ok = ok && f.get_measurement(key) >= 0.0;
                }
            }
            // a second transform without initialize must throw on every locality
            bool threw = false;
            try
            {
                f.fft_2d_r2c();
            }
            catch (const std::logic_error &)
            {
                threw = true;
            }
            ok = ok && threw;
            // --repeat: more initialize + transform rounds on the same object. The host buffers are page-locked only
            // during the transform: the result (not transposed: the input buffer itself) comes back as ordinary host
            // memory, is freed right away or refilled and passed as the next input, which is registered again
            for (std::size_t r = 1; ok && r < repeat; ++r)
            {
                cudaPointerAttributes attr;
                ok = cudaPointerGetAttributes(&attr, out.data()) == cudaSuccess
                     && attr.type == cudaMemoryTypeUnregistered;
                if (!ok)
                {
                    what = "result buffer is not ordinary host memory";
                    break;
                }
                hpxfft::fft2D::distributed::loop_gpu::vector_2d next =
                    !transposed && r % 2 == 1 ? std::move(out)
                                              : hpxfft::fft2D::distributed::loop_gpu::vector_2d(nxl, n_col);
                out = hpxfft::fft2D::distributed::loop_gpu::vector_2d();
                for (std::size_t i = 0; i < nxl; ++i)
                {
                    for (std::size_t j = 0; j < n_col; ++j)
                    {
                        next(i, j) = j < ny ? reference::input_value(x0 + i, j, 0) : kPad;
                    }
                }
                f.initialize(std::move(next), run, "estimate", ny, device);
                out = f.fft_2d_r2c();
                const double err = max_error(out);
                what = "round " + std::to_string(r) + " max_rel_err=" + std::to_string(err);
                ok = err < 1e-10;
            }
        }
    }
    catch (const std::exception &e)
    {
        ok = false;
        what = std::string("exception: ") + e.what();
    }
    std::printf("%s locality %zu gpu2d %zux%zu run=%s transposed=%d %s\n",
                ok ? "PASS" : "FAIL",
                me,
                nx,
                ny,
                run.c_str(),
                int(transposed),
                what.c_str());
    std::fflush(stdout);
    return hpx::finalize();
}
}  // namespace

int main(int argc, char **argv)
{
    namespace po = hpx::program_options;
    po::options_description desc("test_distributed_gpu_2d");
    desc.add_options()("nx", po::value<std::size_t>()->default_value(8), "rows")(
        "ny", po::value<std::size_t>()->default_value(10), "real values per row")(
        "run", po::value<std::string>()->default_value("p2p"), "p2p | all_to_all")(
        "transposed", po::value<bool>()->default_value(false), "transposed output")(
        "expect_throw", po::value<bool>()->default_value(false), "initialize must be rejected")(
        "repeat", po::value<std::size_t>()->default_value(1), "initialize + transform rounds on the same object")(
        "fail_locality",
        po::value<long>()->default_value(-1),
        "the exchange of this locality fails (test hook): the transform must throw everywhere")(
        "expect_what",
        po::value<std::string>()->default_value(""),
        "part of the message of the expected std::invalid_argument")(
        "sync", po::value<bool>()->default_value(false), "barrier after the upload")(
        "overlap", po::value<bool>()->default_value(false), "another object lives until before the transform")(
        "odd_row", po::value<bool>()->default_value(false), "rows of an odd number of values")(
        "high_device", po::value<bool>()->default_value(false), "devices counted from the last one");
    hpx::init_params p;
    p.desc_cmdline = desc;
    // run hpx_main on every locality
    p.cfg = { "hpx.run_hpx_main!=1" };
    return hpx::init(hpx_main, argc, argv, p);
}

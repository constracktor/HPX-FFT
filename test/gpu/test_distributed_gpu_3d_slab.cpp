// Distributed 3D slab GPU FFT correctness test: one case per process invocation on several localities (see
// run_gpu_localities.sh). Every locality builds its x slab of a deterministic random input, runs the GPU FFT and
// compares its block of the result with a naive DFT reference. Prints one PASS or FAIL line per locality.
#include "../../core/include/hpxfft/3D/distributed/loop_gpu.hpp"
#include "../../core/include/hpxfft/util/blocks.hpp"
#include "../common/reference_dft.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/program_options.hpp>
#include <stdexcept>
#include <string>

namespace
{
constexpr double kPad = 1.0e6;

int hpx_main(hpx::program_options::variables_map &vm)
{
    const std::size_t nx = vm["nx"].as<std::size_t>(), ny = vm["ny"].as<std::size_t>(), nz = vm["nz"].as<std::size_t>();
    const std::string run = vm["run"].as<std::string>();
    const bool transposed = vm["transposed"].as<bool>();
    const bool expect_throw = vm["expect_throw"].as<bool>();
    const std::string expect_what = vm["expect_what"].as<std::string>();
    const std::size_t me = hpx::get_locality_id();
    const std::size_t nl = hpx::get_num_localities(hpx::launch::sync);
    const std::size_t dcz = nz / 2 + 1;
    bool ok = true;
    std::string what;
    try
    {
        // --high_device: the devices counted from the last one (with several visible devices, not the device 0
        // that is current on the worker threads at first); otherwise the default device of the class
        int device = -1;
        if (vm["high_device"].as<bool>())
        {
            int ndev = 0;
            cudaGetDeviceCount(&ndev);
            device = ndev > 0 ? ndev - 1 - static_cast<int>(me % ndev) : -1;
        }
        const std::size_t nxl = nx / nl, x0 = me * nxl;
        hpxfft::fft3D::distributed::loop_gpu::slab::vector_3d v(nxl, ny, 2 * dcz);
        for (std::size_t i = 0; i < nxl; ++i)
        {
            for (std::size_t j = 0; j < ny; ++j)
            {
                for (std::size_t k = 0; k < 2 * dcz; ++k)
                {
                    v(i, j, k) = k < nz ? reference::input_value(x0 + i, j, k) : kPad;
                }
            }
        }
        hpxfft::fft3D::distributed::loop_gpu::slab f;
        f.set_transposed_output(transposed);
        f.set_synchronize_after_upload(vm["sync"].as<bool>());
        // a rejection is a std::invalid_argument (with --expect_what in its message); any other exception (e.g. a
        // CUDA failure) is not the expected rejection
        bool initialized = true, rejected = false;
        try
        {
            f.initialize(std::move(v), run, "estimate", nz, device);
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
        if (expect_throw)
        {
            ok = rejected;
        }
        else if (!initialized)
        {
            ok = false;
        }
        else
        {
            auto out = f.fft_3d_r2c();
            reference::rfft3 ref(nx, ny, nz);
            double scale = 0.0;
            for (auto &c : ref.v)
            {
                scale = std::max(scale, std::abs(c));
            }
            const auto yo = hpxfft::util::block_offsets(ny, nl);
            const std::size_t nyl = yo[me + 1] - yo[me];
            // natural: (x_local, y, z); transposed: (y_local, z, x)
            const bool shape_ok = transposed ? (out.n_x() == nyl && out.n_y() == dcz && out.n_z() == 2 * nx)
                                             : (out.n_x() == nxl && out.n_y() == ny && out.n_z() == 2 * dcz);
            if (!shape_ok || f.local_y_count() != nyl || f.local_y_offset() != yo[me])
            {
                ok = false;
                what = "wrong shape";
            }
            else
            {
                double worst = 0.0;
                if (transposed)
                {
                    for (std::size_t y = 0; y < nyl; ++y)
                    {
                        for (std::size_t z = 0; z < dcz; ++z)
                        {
                            for (std::size_t x = 0; x < nx; ++x)
                            {
                                worst = std::max(worst,
                                                 std::abs(reference::cplx(out(y, z, 2 * x), out(y, z, 2 * x + 1))
                                                          - ref.at(x, yo[me] + y, z)));
                            }
                        }
                    }
                }
                else
                {
                    for (std::size_t x = 0; x < nxl; ++x)
                    {
                        for (std::size_t y = 0; y < ny; ++y)
                        {
                            for (std::size_t z = 0; z < dcz; ++z)
                            {
                                worst = std::max(worst,
                                                 std::abs(reference::cplx(out(x, y, 2 * z), out(x, y, 2 * z + 1))
                                                          - ref.at(x0 + x, y, z)));
                            }
                        }
                    }
                }
                what = "max_rel_err=" + std::to_string(worst / scale);
                ok = worst / scale < 1e-10;
                for (const char *key :
                     { "total", "sync", "h2d", "d2h", "first_comm", "first_fftw", "second_fftw", "third_fftw" })
                {
                    ok = ok && f.get_measurement(key) >= 0.0;
                }
            }
            bool threw = false;
            try
            {
                f.fft_3d_r2c();
            }
            catch (const std::logic_error &)
            {
                threw = true;
            }
            ok = ok && threw;
        }
    }
    catch (const std::exception &e)
    {
        ok = false;
        what = std::string("exception: ") + e.what();
    }
    std::printf("%s locality %zu gpu3d %zux%zux%zu run=%s transposed=%d %s\n",
                ok ? "PASS" : "FAIL",
                me,
                nx,
                ny,
                nz,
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
    po::options_description desc("test_distributed_gpu_3d_slab");
    desc.add_options()("nx", po::value<std::size_t>()->default_value(8), "x")(
        "ny", po::value<std::size_t>()->default_value(6), "y")("nz", po::value<std::size_t>()->default_value(10), "z")(
        "run", po::value<std::string>()->default_value("p2p"), "p2p | all_to_all")(
        "transposed", po::value<bool>()->default_value(false), "transposed output")(
        "expect_throw", po::value<bool>()->default_value(false), "initialize must be rejected")(
        "expect_what",
        po::value<std::string>()->default_value(""),
        "part of the message of the expected std::invalid_argument")(
        "sync", po::value<bool>()->default_value(false), "barrier after the upload")(
        "high_device", po::value<bool>()->default_value(false), "devices counted from the last one");
    hpx::init_params p;
    p.desc_cmdline = desc;
    // run hpx_main on every locality
    p.cfg = { "hpx.run_hpx_main!=1" };
    return hpx::init(hpx_main, argc, argv, p);
}

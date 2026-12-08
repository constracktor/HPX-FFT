#include "hpxfft/3D/shared/loop_gpu.hpp"  // for hpxfft::fft3D::shared::loop_gpu
#include "hpxfft/util/create_dir.hpp"
#include <fstream>
#include <hpx/hpx_init.hpp>
#include <iostream>

// 3D r2c FFT on one GPU (cuFFT): H2D, the transform, D2H. --fused=1 (default): one fused cuFFT 3D plan, first_fftw is
// the whole transform and second_fftw and third_fftw are 0; --fused=0: batched r2c in z (first_fftw), strided c2c in y
// (second_fftw) and x (third_fftw)
int hpx_main(hpx::program_options::variables_map &vm)
{
    if (hpx::get_num_localities(hpx::launch::sync) != 1)
    {
        std::cout << "Localities != 1: Abort runtime\n";
        hpx::finalize();
        return 1;
    }
    const bool print_header = vm["header"].as<bool>();
    const int device = vm["device"].as<int>();
    const bool fused = vm["fused"].as<bool>();
    auto t = hpx::chrono::high_resolution_timer();
    const std::size_t nx = vm["nx"].as<std::size_t>(), ny = vm["ny"].as<std::size_t>(), nz = vm["nz"].as<std::size_t>();
    const std::size_t dcz = nz / 2 + 1;
    hpxfft::fft3D::shared::loop_gpu::vector_3d values(
        nx, ny, 2 * dcz, hpxfft::fft3D::shared::loop_gpu::vector_3d::uninitialized);
    for (std::size_t i = 0; i < nx; ++i)
    {
        for (std::size_t j = 0; j < ny; ++j)
        {
            for (std::size_t k = 0; k < 2 * dcz; ++k)
            {
                values(i, j, k) = k < nz ? double(k) : 0.0;
            }
        }
    }
    hpxfft::fft3D::shared::loop_gpu fft_computer;
    fft_computer.set_fused_plan(fused);
    auto start_total = t.now();
    fft_computer.initialize(std::move(values), "estimate", nz, device);
    auto stop_init = t.now();
    values = fft_computer.fft_3d_r2c();
    auto stop_total = t.now();
    const auto total = stop_total - start_total, init = stop_init - start_total;
    const char *keys[] = { "total", "h2d", "first_fftw", "second_fftw", "third_fftw", "d2h", "plan", "plan_flops" };
    // fused: first_fftw is the whole 3D transform, second_fftw and third_fftw are 0
    std::cout << "\nLocality 0 - shared 3D GPU (" << (fused ? "fused 3D plan" : "separate plans")
              << ")\nTotal runtime : " << total << "\nInitialization: " << init;
    for (const char *k : keys)
    {
        std::cout << "\n" << k << ": " << fft_computer.get_measurement(k);
    }
    std::cout << std::endl;
    std::string runtime_file_path = "runtimes/runtimes_hpx_shared_loop_gpu_3d.txt";
    hpxfft::util::create_parent_dir(runtime_file_path);
    std::ofstream runtime_file(runtime_file_path, std::ios_base::app);
    if (print_header)
    {
        runtime_file << "n_threads;n_x;n_y;n_z;total;initialization;";
        for (const char *k : keys)
        {
            runtime_file << (std::string(k) == "total" ? "fft_total" : k) << ";";
        }
        runtime_file << "fused;\n";
    }
    runtime_file << hpx::get_os_thread_count() << ";" << nx << ";" << ny << ";" << nz << ";" << total << ";" << init
                 << ";";
    for (const char *k : keys)
    {
        runtime_file << fft_computer.get_measurement(k) << ";";
    }
    runtime_file << fused << ";\n";
    return hpx::finalize();
}

int main(int argc, char *argv[])
{
    using namespace hpx::program_options;
    options_description desc;
    desc.add_options()("nx", value<std::size_t>()->default_value(8), "x dimension")(
        "ny", value<std::size_t>()->default_value(8), "y dimension")(
        "nz", value<std::size_t>()->default_value(8), "z dimension")(
        "device", value<int>()->default_value(-1), "CUDA device (default: the current one)")(
        "fused",
        value<bool>()->default_value(1),
        "One fused cuFFT 3D plan (default: true; first_fftw is then the whole transform) or separate plans per "
        "direction")("header", value<bool>()->default_value(0), "Write runtime file header");
    hpx::init_params init_args;
    init_args.desc_cmdline = desc;
    return hpx::init(argc, argv, init_args);
}

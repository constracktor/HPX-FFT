#include "hpxfft/2D/shared/loop_gpu.hpp"  // for hpxfft::fft2D::shared::loop_gpu
#include "hpxfft/util/create_dir.hpp"     // for hpxfft::util::create_parent_dir
#include "hpxfft/util/print_vector_2d.hpp"
#include <fstream>
#include <hpx/hpx_init.hpp>
#include <iostream>

// 2D r2c FFT on one GPU (cuFFT): H2D, the transform, D2H. --fused=1 (default): one fused cuFFT 2D plan, first_fftw is
// the whole transform and second_fftw is 0; --fused=0: batched r2c of the rows (first_fftw), then batched strided c2c
// of the columns (second_fftw)
int hpx_main(hpx::program_options::variables_map &vm)
{
    if (hpx::get_num_localities(hpx::launch::sync) != 1)
    {
        std::cout << "Localities != 1: Abort runtime\n";
        hpx::finalize();
        return 1;
    }
    const std::string plan_flag = vm["plan"].as<std::string>();
    const bool print_result = vm["result"].as<bool>();
    const bool print_header = vm["header"].as<bool>();
    const int device = vm["device"].as<int>();
    const bool fused = vm["fused"].as<bool>();
    auto t = hpx::chrono::high_resolution_timer();
    const std::size_t dim_c_x = vm["nx"].as<std::size_t>();
    const std::size_t dim_r_y = vm["ny"].as<std::size_t>();
    const std::size_t dim_c_y = dim_r_y / 2 + 1;

    hpxfft::fft2D::shared::loop_gpu::vector_2d values_vec(
        dim_c_x, 2 * dim_c_y, hpxfft::fft2D::shared::loop_gpu::vector_2d::uninitialized);
    for (std::size_t i = 0; i < dim_c_x; ++i)
    {
        for (std::size_t j = 0; j < 2 * dim_c_y; ++j)
        {
            values_vec(i, j) = j < dim_r_y ? double(j) : 0.0;
        }
    }

    hpxfft::fft2D::shared::loop_gpu fft_computer;
    fft_computer.set_fused_plan(fused);
    auto start_total = t.now();
    fft_computer.initialize(std::move(values_vec), plan_flag, dim_r_y, device);
    auto stop_init = t.now();
    values_vec = fft_computer.fft_2d_r2c();
    auto stop_total = t.now();
    if (print_result)
    {
        hpxfft::util::print_vector_2d(values_vec);
    }

    const auto total = stop_total - start_total;
    const auto init = stop_init - start_total;
    // fused: first_fftw is the whole 2D transform, second_fftw is 0
    std::string msg = fused ? "\nLocality 0 - shared GPU (fused 2D plan)\n"
                              "Total runtime : {1}\n"
                              "Initialization: {2}\n"
                              "FFT 2D runtime: {3}\n"
                              "H2D           : {4}\n"
                              "cuFFT 2D r2c  : {5}\n"
                              "(unused)      : {6}\n"
                              "D2H           : {7}\n"
                              "Plan time     : {8}\n"
                              "Plan flops    : {9}\n"
                            : "\nLocality 0 - shared GPU (separate plans)\n"
                              "Total runtime : {1}\n"
                              "Initialization: {2}\n"
                              "FFT 2D runtime: {3}\n"
                              "H2D           : {4}\n"
                              "cuFFT r2c rows: {5}\n"
                              "cuFFT c2c cols: {6}\n"
                              "D2H           : {7}\n"
                              "Plan time     : {8}\n"
                              "Plan flops    : {9}\n";
    hpx::util::format_to(
        std::cout,
        msg,
        total,
        init,
        fft_computer.get_measurement("total"),
        fft_computer.get_measurement("h2d"),
        fft_computer.get_measurement("first_fftw"),
        fft_computer.get_measurement("second_fftw"),
        fft_computer.get_measurement("d2h"),
        fft_computer.get_measurement("plan"),
        fft_computer.get_measurement("plan_flops"))
        << std::flush;

    std::string runtime_file_path = "runtimes/runtimes_hpx_shared_loop_gpu.txt";
    hpxfft::util::create_parent_dir(runtime_file_path);
    std::ofstream runtime_file(runtime_file_path, std::ios_base::app);
    // fused = 1: first_fftw is the whole transform, second_fftw is 0
    if (print_header)
    {
        runtime_file << "n_threads;n_x;n_y;plan;total;initialization;fft_2d_total;h2d;first_fftw;second_fftw;d2h;"
                        "plan_time;plan_flops;fused;\n";
    }
    runtime_file << hpx::get_os_thread_count() << ";" << dim_c_x << ";" << dim_r_y << ";" << plan_flag << ";" << total
                 << ";" << init << ";" << fft_computer.get_measurement("total") << ";"
                 << fft_computer.get_measurement("h2d") << ";" << fft_computer.get_measurement("first_fftw") << ";"
                 << fft_computer.get_measurement("second_fftw") << ";" << fft_computer.get_measurement("d2h") << ";"
                 << fft_computer.get_measurement("plan") << ";" << fft_computer.get_measurement("plan_flops") << ";"
                 << fused << ";\n";
    runtime_file.close();

    std::string plan_file_path = "plans/plan_hpx_shared_loop_gpu.txt";
    hpxfft::util::create_parent_dir(plan_file_path);
    fft_computer.write_plans_to_file(plan_file_path);
    return hpx::finalize();
}

int main(int argc, char *argv[])
{
    using namespace hpx::program_options;
    options_description desc_commandline;
    desc_commandline.add_options()(
        "result", value<bool>()->default_value(0), "Print generated results (default: false)")(
        "nx", value<std::size_t>()->default_value(8), "Total x dimension")(
        "ny", value<std::size_t>()->default_value(14), "Total y dimension")(
        "plan", value<std::string>()->default_value("estimate"), "Accepted for parity with the CPU examples (ignored)")(
        "device", value<int>()->default_value(-1), "CUDA device (default: the current one)")(
        "fused",
        value<bool>()->default_value(1),
        "One fused cuFFT 2D plan (default: true; first_fftw is then the whole transform) or separate row and column "
        "plans")("header", value<bool>()->default_value(0), "Write runtime file header");
    hpx::init_params init_args;
    init_args.desc_cmdline = desc_commandline;
    return hpx::init(argc, argv, init_args);
}

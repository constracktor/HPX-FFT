#include "hpxfft/2D/distributed/agas.hpp"  // for hpxfft::fft2D::distributed::agas, hpxfft::fft2D::distributed::vector_2d
#include "hpxfft/util/create_dir.hpp"      // for hpxfft::util::create_parent_dir
#include "hpxfft/util/fftw_wisdom.hpp"     // for hpxfft::util::import_wisdom, hpxfft::util::export_wisdom
#include "hpxfft/util/print_vector_2d.hpp"  // for hpxfft::util::print_vector_2d
#include <chrono>                           // for std::chrono::seconds
#include <fstream>                          // for std::ofstream
#include <hpx/hpx_init.hpp>
#include <hpx/parallel/algorithms/for_loop.hpp>
#include <iostream>  // for std::cout
#include <numeric>   // for std::iota
#include <thread>    // for std::this_thread::sleep_for

int hpx_main(hpx::program_options::variables_map &vm)
{
    ////////////////////////////////////////////////////////////////
    // Parameters and Data structures
    const std::size_t this_locality = hpx::get_locality_id();
    const std::size_t num_localities = hpx::get_num_localities(hpx::launch::sync);
    const std::string run_flag = vm["run"].as<std::string>();
    const std::string plan_flag = vm["plan"].as<std::string>();
    std::string wisdom_file = vm["wisdom_file"].as<std::string>();
    bool print_result = vm["result"].as<bool>();
    bool print_header = vm["header"].as<bool>();
    // time measurement
    auto t = hpx::chrono::high_resolution_timer();
    // FFT dimension parameters
    const std::size_t dim_c_x = vm["nx"].as<std::size_t>();  // N_X;
    const std::size_t dim_r_y = vm["ny"].as<std::size_t>();  // N_Y;
    const std::size_t dim_c_y = dim_r_y / 2 + 1;
    // division parameter
    // every locality passes an equal block of nx / L rows; the agas component derives ny from the row length (ny
    // even) and splits the ny / 2 + 1 complex values in y into equal blocks
    const std::size_t n_x_local = dim_c_x / num_localities;
    if (n_x_local * num_localities != dim_c_x || dim_r_y % 2 != 0 || dim_c_y % num_localities != 0)
    {
        if (this_locality == 0)
        {
            std::cout << "The 2D agas component needs an even ny and nx and ny / 2 + 1 divisible by the number of "
                         "localities (nx = "
                      << dim_c_x << ", ny = " << dim_r_y << ", ny / 2 + 1 = " << dim_c_y << ", " << num_localities
                      << " localities), ending program" << std::endl;
        }
        hpx::finalize();
        return 1;
    }

    ////////////////////////////////////////////////////////////////
    // Initialization
    hpxfft::fft2D::distributed::vector_2d values_vec(
        n_x_local, 2 * dim_c_y, hpxfft::fft2D::distributed::vector_2d::uninitialized);
    hpx::experimental::for_loop(
        hpx::execution::par,
        std::size_t(0),
        n_x_local,
        [&](std::size_t i)
        {
            for (std::size_t j = 0; j < 2 * dim_c_y; ++j)
            {
                values_vec(i, j) = j < dim_r_y ? double(j) : 0.0;
            }
        });

    ////////////////////////////////////////////////////////////////
    // Computation
    hpxfft::fft2D::distributed::agas fft_computer;
    // optional: import saved planner knowledge before the first plan
    wisdom_file = hpxfft::util::wisdom_file_name(
        wisdom_file,
        "distributed_agas_2d",
        plan_flag,
        { dim_c_x, dim_r_y },
        hpx::get_num_localities(hpx::launch::sync),
        hpx::get_os_thread_count());
    if (!wisdom_file.empty() && !hpxfft::util::import_wisdom(wisdom_file) && hpx::get_locality_id() == 0)
    {
        std::cout << "No FFTW wisdom imported from " << wisdom_file << "\n";
    }
    auto start_total = t.now();
    hpx::future<void> future_initialize = fft_computer.initialize(std::move(values_vec), run_flag, plan_flag);
    future_initialize.get();
    auto stop_init = t.now();
    hpx::future<hpxfft::fft2D::distributed::vector_2d> future_result = fft_computer.fft_2d_r2c();
    values_vec = future_result.get();
    auto stop_total = t.now();

    // optional: print results
    if (print_result)
    {
        std::this_thread::sleep_for(std::chrono::seconds(this_locality));
        hpxfft::util::print_vector_2d(values_vec);
    }

    ////////////////////////////////////////////////////////////////
    // Postprocessing
    // print runtimes if on locality 0
    if (this_locality == 0)
    {
        auto total = stop_total - start_total;
        auto init = stop_init - start_total;
        auto fft2d = stop_total - stop_init;
        std::string msg =
            "\nLocality {5} - {1}\n"
            "Total runtime : {2}\n"
            "Initialization: {3}\n"
            "FFT 2D runtime: {4}\n";
        hpx::util::format_to(std::cout, msg, run_flag, total, init, fft2d, this_locality) << std::flush;

        std::string runtime_file_path = "runtimes/runtimes_hpx_distributed_agas.txt";
        hpxfft::util::create_parent_dir(runtime_file_path);
        std::ofstream runtime_file;
        runtime_file.open(runtime_file_path, std::ios_base::app);

        if (print_header)
        {
            runtime_file << "n_threads;n_x;n_y;plan;run_flag;total;initialization;" << "fft_2d_total;\n";
        }
        runtime_file << hpx::get_os_thread_count() << ";" << dim_c_x << ";" << dim_r_y << ";" << plan_flag << ";"
                     << run_flag << ";" << total << ";" << init << ";" << fft2d << ";\n";
        runtime_file.close();
    }

    // export the planner knowledge; only locality 0 writes, the plans of all localities have the same sizes
    if (this_locality == 0 && !wisdom_file.empty())
    {
        hpxfft::util::export_wisdom(wisdom_file);
    }

    ////////////////////////////////////////////////////////////////
    // Finalize HPX runtime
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
        "plan", value<std::string>()->default_value("estimate"), "FFTW plan (default: estimate)")(
        "wisdom_file",
        value<std::string>()->default_value(""),
        "FFTW wisdom file: imported before and exported after planning (default: none)")(
        "run",
        value<std::string>()->default_value("scatter"),
        "Choose 2d FFT algorithm communication: scatter or all_to_all")(
        "header", value<bool>()->default_value(0), "Write runtime file header");

    // Initialize and run HPX, this example requires to run hpx_main on all
    // localities
    const std::vector<std::string> cfg = { "hpx.run_hpx_main!=1" };

    hpx::init_params init_args;
    init_args.desc_cmdline = desc_commandline;
    init_args.cfg = cfg;

    return hpx::init(argc, argv, init_args);
}

#include "hpxfft/2D/distributed/loop.hpp"  // for hpxfft::fft2D::distributed::loop, hpxfft::fft2D::distributed::vector_2d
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
    bool transposed_out = vm["transposed_out"].as<bool>();
    // time measurement
    auto t = hpx::chrono::high_resolution_timer();
    // FFT dimension parameters
    const std::size_t dim_c_x = vm["nx"].as<std::size_t>();  // N_X;
    const std::size_t dim_r_y = vm["ny"].as<std::size_t>();  // N_Y;
    const std::size_t dim_c_y = dim_r_y / 2 + 1;
    // division parameter
    // every locality passes an equal block of nx / L rows; y (redistributed) needs no divisibility
    const std::size_t n_x_local = dim_c_x / num_localities;
    if (n_x_local * num_localities != dim_c_x)
    {
        if (this_locality == 0)
        {
            std::cout << "nx (" << dim_c_x << ") must be divisible by the number of localities (" << num_localities
                      << "), ending program" << std::endl;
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
    hpxfft::fft2D::distributed::loop fft_computer;
    fft_computer.set_transposed_output(transposed_out);
    fft_computer.set_hierarchical_parameters(
        vm["hier_arity"].as<std::size_t>(), vm["hier_threshold"].as<std::size_t>());
    // optional: import saved planner knowledge before the first plan
    wisdom_file = hpxfft::util::wisdom_file_name(
        wisdom_file,
        "distributed_loop_2d",
        plan_flag,
        { dim_c_x, dim_r_y },
        hpx::get_num_localities(hpx::launch::sync),
        hpx::get_os_thread_count());
    if (!wisdom_file.empty() && !hpxfft::util::import_wisdom(wisdom_file) && hpx::get_locality_id() == 0)
    {
        std::cout << "No FFTW wisdom imported from " << wisdom_file << "\n";
    }
    // --repeat > 1: initialize and transform several times in this process (the set-up of the first transform, e.g. the
    // connections of the parcelport, then only costs the first iteration); every iteration is printed by locality 0 as
    // "iteration;<i>;<fft 2d runtime>" (seconds)
    const std::size_t repeat = vm["repeat"].as<std::size_t>();
    auto start_total = t.now();
    auto stop_init = start_total;
    auto stop_total = start_total;
    for (std::size_t iteration = 0; iteration < repeat; ++iteration)
    {
        if (iteration > 0)
        {
            values_vec = hpxfft::fft2D::distributed::vector_2d(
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
        }
        start_total = t.now();
        fft_computer.initialize(std::move(values_vec), run_flag, plan_flag, dim_r_y);
        stop_init = t.now();
        values_vec = fft_computer.fft_2d_r2c();
        stop_total = t.now();
        if (repeat > 1 && this_locality == 0)
        {
            std::cout << "iteration;" << iteration << ";" << fft_computer.get_measurement("total") << std::endl;
        }
    }

    // optional: print results
    if (print_result)
    {
        std::this_thread::sleep_for(std::chrono::seconds(this_locality));
        print_vector_2d(values_vec);
    }

    ////////////////////////////////////////////////////////////////
    // Postprocessing
    // print and store runtimes if on locality 0
    if (this_locality == 0)
    {
        auto total = stop_total - start_total;
        auto init = stop_init - start_total;
        std::string msg =
            "\nLocality {13} -  {1}:\n"
            "Total runtime : {2}\n"
            "Initialization: {3}\n"
            "FFT 2D runtime: {4}\n"
            "FFTW r2c      : {5}\n"
            "First split   : {6}\n"
            "First comm    : {7}\n"
            "First trans   : {8}\n"
            "FFTW c2c      : {9}\n"
            "Second split  : {10}\n"
            "Second comm   : {11}\n"
            "Second trans  : {12}\n";
        hpx::util::format_to(
            std::cout,
            msg,
            run_flag,
            total,
            init,
            fft_computer.get_measurement("total"),
            fft_computer.get_measurement("first_fftw"),
            fft_computer.get_measurement("first_split"),
            fft_computer.get_measurement("first_comm"),
            fft_computer.get_measurement("first_trans"),
            fft_computer.get_measurement("second_fftw"),
            fft_computer.get_measurement("second_split"),
            fft_computer.get_measurement("second_comm"),
            fft_computer.get_measurement("second_trans"),
            this_locality)
            << std::flush;

        std::string runtime_file_path = "runtimes/runtimes_hpx_distributed_loop.txt";
        hpxfft::util::create_parent_dir(runtime_file_path);
        std::ofstream runtime_file;
        runtime_file.open(runtime_file_path, std::ios_base::app);

        if (print_header)
        {
            const char *header =
                "n_threads;"
                "n_x;"
                "n_y;"
                "plan;"
                "comm_flag;"
                "transposed_out;"
                "total;"
                "initialization;"
                "fft_2d_total;"
                "first_fftw;"
                "first_split;"
                "first_comm;"
                "first_trans;"
                "second_fftw;"
                "second_split;"
                "second_comm;"
                "second_trans;\n";
            runtime_file << header;
        }
        runtime_file << hpx::get_os_thread_count() << ";" << dim_c_x << ";" << dim_r_y << ";" << plan_flag << ";"
                     << run_flag << ";" << transposed_out << ";" << total << ";" << init << ";"
                     << fft_computer.get_measurement("total") << ";" << fft_computer.get_measurement("first_fftw")
                     << ";" << fft_computer.get_measurement("first_split") << ";"
                     << fft_computer.get_measurement("first_comm") << ";" << fft_computer.get_measurement("first_trans")
                     << ";" << fft_computer.get_measurement("second_fftw") << ";"
                     << fft_computer.get_measurement("second_split") << ";"
                     << fft_computer.get_measurement("second_comm") << ";"
                     << fft_computer.get_measurement("second_trans") << ";\n";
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
        "Communication: scatter (default), all_to_all (direct exchange), all_to_all_routed, scatter_hierarchical")(
        "repeat", value<std::size_t>()->default_value(1), "Initialize and transform this many times (default: 1)")(
        "header", value<bool>()->default_value(0), "Write runtime file header")(
        "transposed_out",
        value<bool>()->default_value(0),
        "Skip the final transpose and keep the result in (y_local, x) layout (default: false)")(
        "hier_arity",
        value<std::size_t>()->default_value(2),
        "Children per node of the hierarchical communicators (run=scatter_hierarchical)")(
        "hier_threshold",
        value<std::size_t>()->default_value(16),
        "Localities below which the hierarchical communicators are flat; 0 forces a tree");

    // Initialize and run HPX, this example requires to run hpx_main on all
    // localities
    const std::vector<std::string> cfg = { "hpx.run_hpx_main!=1" };

    hpx::init_params init_args;
    init_args.desc_cmdline = desc_commandline;
    init_args.cfg = cfg;
    return hpx::init(argc, argv, init_args);
}

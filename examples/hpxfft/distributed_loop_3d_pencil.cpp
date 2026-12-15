#include "hpxfft/3D/distributed/loop.hpp"  // for hpxfft::fft3D::distributed::loop, hpxfft::fft3D::distributed::vector_3d
#include "hpxfft/util/create_dir.hpp"      // for hpxfft::util::create_parent_dir
#include "hpxfft/util/fftw_wisdom.hpp"     // for hpxfft::util::import_wisdom, hpxfft::util::export_wisdom
#include "hpxfft/util/print_vector_3d.hpp"  // for hpxfft::util::print_vector_3d
#include "zero_fill.hpp"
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
    const std::size_t localities_per_dir = static_cast<std::size_t>(std::sqrt((double) num_localities));
    const std::string run_flag = vm["run"].as<std::string>();
    const std::string plan_flag = vm["plan"].as<std::string>();
    std::string wisdom_file = vm["wisdom_file"].as<std::string>();
    bool print_result = vm["result"].as<bool>();
    bool print_header = vm["header"].as<bool>();
    bool transposed_out = vm["transposed_out"].as<bool>();
    const int warmup = vm["warmup"].as<int>();
    // time measurement
    auto t = hpx::chrono::high_resolution_timer();
    // FFT dimension parameters
    const std::size_t dim_c_x = vm["nx"].as<std::size_t>();  // N_X;
    const std::size_t dim_c_y = vm["ny"].as<std::size_t>();  // N_Y;
    const std::size_t dim_r_z = vm["nz"].as<std::size_t>();
    const std::size_t dim_c_z = dim_r_z / 2 + 1;
    // division parameter
    // P x P localities, every one passes an equal block of nx / P x ny / P; z (redistributed) needs no divisibility
    const std::size_t n_x_local = dim_c_x / localities_per_dir;
    const std::size_t n_y_local = dim_c_y / localities_per_dir;
    if (localities_per_dir * localities_per_dir != num_localities || n_x_local * localities_per_dir != dim_c_x
        || n_y_local * localities_per_dir != dim_c_y)
    {
        if (this_locality == 0)
        {
            std::cout << "The pencil decomposition needs a square number of localities P x P (" << num_localities
                      << " given) and nx (" << dim_c_x << ") and ny (" << dim_c_y << ") divisible by P, ending program"
                      << std::endl;
        }
        hpx::finalize();
        return 1;
    }

    ////////////////////////////////////////////////////////////////
    // Initialization
    hpxfft::fft3D::distributed::vector_3d values_vec = hpxfft::fft3D::distributed::vector_3d(
        n_x_local, n_y_local, 2 * dim_c_z, hpxfft::fft3D::distributed::vector_3d::uninitialized);
    hpxfft::fft3D::distributed::loop::pencil fft_computer;
    fft_computer.set_transposed_output(transposed_out);
    fft_computer.set_hierarchical_parameters(
        vm["hier_arity"].as<std::size_t>(), vm["hier_threshold"].as<std::size_t>());

    hpx::experimental::for_loop(
        hpx::execution::par,
        std::size_t(0),
        n_x_local,
        [&](std::size_t i)
        {
            for (std::size_t j = 0; j < n_y_local; ++j)
            {
                for (std::size_t k = 0; k < 2 * dim_c_z; ++k)
                {
                    values_vec(i, j, k) =
                        k < dim_r_z ? double((this_locality * n_x_local + i) * 10'000 + j * 100 + k) : 0.0;
                }
            }
        });

    ////////////////////////////////////////////////////////////////
    // Computation
    if (print_result)
    {
        std::this_thread::sleep_for(std::chrono::seconds(this_locality + 1));
        print_vector_3d(values_vec);
    }

    // Computation
    // optional: import saved planner knowledge before the first plan
    wisdom_file = hpxfft::util::wisdom_file_name(
        wisdom_file,
        "distributed_loop_3d_pencil",
        plan_flag,
        { dim_c_x, dim_c_y, dim_r_z },
        hpx::get_num_localities(hpx::launch::sync),
        hpx::get_os_thread_count());
    if (!wisdom_file.empty() && !hpxfft::util::import_wisdom(wisdom_file) && hpx::get_locality_id() == 0)
    {
        std::cout << "No FFTW wisdom imported from " << wisdom_file << "\n";
    }
    hpx::distributed::barrier("starting Barrier").wait();
    // untimed warm-up transforms (--warmup, default 1): the first exchange of a process also sets up the network
    // connections, and with the buffer pool (HPXFFT_BUFFER_POOL) later exchanges reuse the memory of this one
    for (int w = 0; w < warmup; ++w)
    {
        hpxfft::fft3D::distributed::vector_3d warm_vec(
            n_x_local, n_y_local, 2 * dim_c_z, hpxfft::fft3D::distributed::vector_3d::uninitialized);
        zero_in_parallel(warm_vec, n_x_local);
        hpxfft::fft3D::distributed::loop::pencil warm;
        warm.set_transposed_output(transposed_out);
        warm.set_hierarchical_parameters(vm["hier_arity"].as<std::size_t>(), vm["hier_threshold"].as<std::size_t>());
        hpx::distributed::barrier("Warm-up barrier " + std::to_string(w)).wait();
        warm.initialize(std::move(warm_vec), run_flag, plan_flag, dim_r_z);
        warm_vec = warm.fft_3d_r2c();
    }
    auto start_total = t.now();
    fft_computer.initialize(std::move(values_vec), run_flag, plan_flag, dim_r_z);
    hpx::distributed::barrier("initialize Barrier").wait();
    auto stop_init = t.now();
    values_vec = fft_computer.fft_3d_r2c();
    auto stop_total = t.now();

    // optional: print results
    if (print_result)
    {
        std::this_thread::sleep_for(std::chrono::seconds(this_locality + 1));
        print_vector_3d(values_vec);
    }
    ////////////////////////////////////////////////////////////////
    // Postprocessing
    // print and store runtimes if on locality 0
    auto total = stop_total - start_total;
    auto init = stop_init - start_total;
    if (this_locality == 0)
    {
        std::string msg =
            "\nLocality {20} -  {1} pencil decomposition:\n"
            "Total runtime : {2}\n"
            "Initialization: {3}\n"
            "FFT 3D runtime: {4}\n"
            "FFTW r2c z    : {5}\n"
            "First split   : {6}\n"
            "First comm    : {7}\n"
            "First permute : {8}\n"
            "FFTW c2c y    : {9}\n"
            "Second split  : {10}\n"
            "Second comm   : {11}\n"
            "Second permute: {12}\n"
            "FFTW c2c x    : {13}\n"
            "Third split   : {14}\n"
            "Third comm    : {15}\n"
            "Third permute : {16}\n"
            "Fourth split  : {17}\n"
            "Fourth comm   : {18}\n"
            "Fourth permute: {19}\n";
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
            fft_computer.get_measurement("first_permute"),
            fft_computer.get_measurement("second_fftw"),
            fft_computer.get_measurement("second_split"),
            fft_computer.get_measurement("second_comm"),
            fft_computer.get_measurement("second_permute"),
            fft_computer.get_measurement("third_fftw"),
            fft_computer.get_measurement("third_split"),
            fft_computer.get_measurement("third_comm"),
            fft_computer.get_measurement("third_permute"),
            fft_computer.get_measurement("fourth_split"),
            fft_computer.get_measurement("fourth_comm"),
            fft_computer.get_measurement("fourth_permute"),
            this_locality)
            << std::flush;

        std::string runtime_file_path = "runtimes/runtimes_hpx_distributed_loop_3d_pencil.txt";
        hpxfft::util::create_parent_dir(runtime_file_path);
        std::ofstream runtime_file;
        runtime_file.open(runtime_file_path, std::ios_base::app);

        if (print_header)
        {
            const char *header =
                "n_ranks;"
                "n_threads;"
                "n_x;"
                "n_y;"
                "n_z;"
                "plan;"
                "comm_flag;"
                "transposed_out;"
                "total;"
                "initialization;"
                "fft_3d_total;"
                "first_fftw;"
                "first_split;"
                "first_comm;"
                "first_permute;"
                "second_fftw;"
                "second_split;"
                "second_comm;"
                "second_permute;"
                "third_fftw;"
                "third_split;"
                "third_comm;"
                "third_permute;"
                "fourth_split;"
                "fourth_comm;"
                "fourth_permute;\n";
            runtime_file << header;
        }
        runtime_file
            << num_localities << ";" << hpx::get_os_thread_count() << ";" << dim_c_x << ";" << dim_c_y << ";" << dim_r_z
            << ";" << plan_flag << ";" << run_flag << ";" << transposed_out << ";" << total << ";" << init << ";"
            << fft_computer.get_measurement("total") << ";" << fft_computer.get_measurement("first_fftw") << ";"
            << fft_computer.get_measurement("first_split") << ";" << fft_computer.get_measurement("first_comm") << ";"
            << fft_computer.get_measurement("first_permute") << ";" << fft_computer.get_measurement("second_fftw")
            << ";" << fft_computer.get_measurement("second_split") << ";" << fft_computer.get_measurement("second_comm")
            << ";" << fft_computer.get_measurement("second_permute") << ";"
            << fft_computer.get_measurement("third_fftw") << ";" << fft_computer.get_measurement("third_split") << ";"
            << fft_computer.get_measurement("third_comm") << ";" << fft_computer.get_measurement("third_permute") << ";"
            << fft_computer.get_measurement("fourth_split") << ";" << fft_computer.get_measurement("fourth_comm") << ";"
            << fft_computer.get_measurement("fourth_permute") << ";\n";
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
        "ny", value<std::size_t>()->default_value(8), "Total y dimension")(
        "nz", value<std::size_t>()->default_value(8), "Total z dimension")(
        "plan", value<std::string>()->default_value("estimate"), "FFTW plan (default: estimate)")(
        "wisdom_file",
        value<std::string>()->default_value(""),
        "FFTW wisdom file: imported before and exported after planning (default: none)")(
        "run",
        value<std::string>()->default_value("scatter"),
        "Communication: scatter (default), all_to_all (direct exchange), all_to_all_routed, scatter_async, "
        "scatter_hierarchical")("header", value<bool>()->default_value(0), "Write runtime file header")(
        "warmup",
        value<int>()->default_value(1),
        "Untimed transforms before the timed one (default: 1)")(
        "transposed_out",
        value<bool>()->default_value(0),
        "Skip the final exchanges and keep the result in y-z-x layout (default: false)")(
        "hier_arity",
        value<std::size_t>()->default_value(2),
        "Children per node of the hierarchical communicators (run=scatter_hierarchical)")(
        "hier_threshold",
        value<std::size_t>()->default_value(16),
        "Localities per group below which the hierarchical communicators are flat; 0 forces a tree");

    // Initialize and run HPX, this example requires to run hpx_main on all
    // localities
    const std::vector<std::string> cfg = { "hpx.run_hpx_main!=1" };

    hpx::init_params init_args;
    init_args.desc_cmdline = desc_commandline;
    init_args.cfg = cfg;
    return hpx::init(argc, argv, init_args);
}

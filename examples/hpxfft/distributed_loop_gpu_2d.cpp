#include "hpxfft/2D/distributed/loop_gpu.hpp"  // for hpxfft::fft2D::distributed::loop_gpu
#include "hpxfft/util/create_dir.hpp"
#include "hpxfft/util/print_vector_2d.hpp"
#include <fstream>
#include <hpx/hpx_init.hpp>
#include <iostream>

// 2D r2c FFT on several localities with one GPU each (cuFFT); the GPUs exchange hpx::thrust::device_vector rows
int hpx_main(hpx::program_options::variables_map &vm)
{
    const std::size_t this_locality = hpx::get_locality_id();
    const std::size_t num_localities = hpx::get_num_localities(hpx::launch::sync);
    const std::string run_flag = vm["run"].as<std::string>();
    const std::string plan_flag = vm["plan"].as<std::string>();
    const bool print_result = vm["result"].as<bool>();
    const bool print_header = vm["header"].as<bool>();
    const bool transposed_out = vm["transposed_out"].as<bool>();
    const int device = vm["device"].as<int>();
    const std::string transport_label = vm["transport_label"].as<std::string>();
    auto t = hpx::chrono::high_resolution_timer();
    const std::size_t dim_c_x = vm["nx"].as<std::size_t>();
    const std::size_t dim_r_y = vm["ny"].as<std::size_t>();
    const std::size_t dim_c_y = dim_r_y / 2 + 1;
    const std::size_t n_x_local = dim_c_x / num_localities;
    if (n_x_local * num_localities != dim_c_x)
    {
        if (this_locality == 0)
        {
            std::cout << "nx (" << dim_c_x << ") must be divisible by the number of localities (" << num_localities
                      << "), ending program" << std::endl;
        }
        return hpx::finalize();
    }

    hpxfft::fft2D::distributed::loop_gpu::vector_2d values_vec(
        n_x_local, 2 * dim_c_y, hpxfft::fft2D::distributed::loop_gpu::vector_2d::uninitialized);
    for (std::size_t i = 0; i < n_x_local; ++i)
    {
        for (std::size_t j = 0; j < 2 * dim_c_y; ++j)
        {
            values_vec(i, j) = j < dim_r_y ? double(j) : 0.0;
        }
    }

    hpxfft::fft2D::distributed::loop_gpu fft_computer;
    fft_computer.set_transposed_output(transposed_out);
    fft_computer.set_synchronize_after_upload(vm["sync"].as<bool>());
    // --repeat > 1: initialize and transform several times in this process (the first transport setup, e.g. the
    // communicators of the NCCL conduit, then only costs the first iteration); every iteration is printed as
    // "iteration;<i>;<total>;<h2d>;<d2h>;<sync>" (seconds)
    const std::size_t repeat = vm["repeat"].as<std::size_t>();
    auto start_total = t.now();
    auto stop_init = start_total;
    auto stop_total = start_total;
    for (std::size_t iteration = 0; iteration < repeat; ++iteration)
    {
        if (iteration > 0)
        {
            values_vec = hpxfft::fft2D::distributed::loop_gpu::vector_2d(
                n_x_local, 2 * dim_c_y, hpxfft::fft2D::distributed::loop_gpu::vector_2d::uninitialized);
            for (std::size_t i = 0; i < n_x_local; ++i)
            {
                for (std::size_t j = 0; j < 2 * dim_c_y; ++j)
                {
                    values_vec(i, j) = j < dim_r_y ? double(j) : 0.0;
                }
            }
        }
        start_total = t.now();
        fft_computer.initialize(std::move(values_vec), run_flag, plan_flag, dim_r_y, device);
        stop_init = t.now();
        values_vec = fft_computer.fft_2d_r2c();
        stop_total = t.now();
        if (repeat > 1 && hpx::get_locality_id() == 0)  // one line per iteration, from locality 0 only
        {
            std::cout << "iteration;" << iteration << ";" << fft_computer.get_measurement("total") << ";"
                      << fft_computer.get_measurement("h2d") << ";" << fft_computer.get_measurement("d2h") << ";"
                      << fft_computer.get_measurement("sync") << std::endl;
        }
    }
    if (print_result)
    {
        hpxfft::util::print_vector_2d(values_vec);
    }

    const auto total = stop_total - start_total;
    const auto init = stop_init - start_total;
    const char *keys[] = { "total",       "h2d",          "first_fftw",  "first_split", "first_comm", "sync",
                           "second_fftw", "second_split", "second_comm", "d2h",         "plan",       "plan_flops" };
    std::cout << "\nLocality " << this_locality << " - distributed GPU - " << run_flag << "\nTotal runtime : " << total
              << "\nInitialization: " << init;
    for (const char *k : keys)
    {
        std::cout << "\n" << k << ": " << fft_computer.get_measurement(k);
    }
    std::cout << std::endl;

    if (this_locality == 0)
    {
        std::string runtime_file_path = "runtimes/runtimes_hpx_distributed_loop_gpu.txt";
        hpxfft::util::create_parent_dir(runtime_file_path);
        std::ofstream runtime_file(runtime_file_path, std::ios_base::app);
        if (print_header)
        {
            runtime_file << "n_threads;n_x;n_y;n_localities;run_flag;transposed_out;total;initialization;";
            for (const char *k : keys)
            {
                runtime_file << (std::string(k) == "total" ? "fft_total" : k) << ";";
            }
            // appended after the old columns: readers of the old layout still find theirs in place
            runtime_file << "transport;\n";
        }
        runtime_file << hpx::get_os_thread_count() << ";" << dim_c_x << ";" << dim_r_y << ";" << num_localities << ";"
                     << run_flag << ";" << transposed_out << ";" << total << ";" << init << ";";
        for (const char *k : keys)
        {
            runtime_file << fft_computer.get_measurement(k) << ";";
        }
        runtime_file << transport_label << ";\n";
    }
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
        "run",
        value<std::string>()->default_value("mailbox"),
        "Exchange of the GPUs: mailbox (default), p2p or all_to_all (needs at least three localities)")(
        "device", value<int>()->default_value(-1), "CUDA device (default: SLURM_LOCALID modulo the devices)")(
        "transport_label",
        value<std::string>()->default_value("unknown"),
        "Name of the transport recorded in the runtime file (column transport; the program does not choose it)")(
        "repeat", value<std::size_t>()->default_value(1), "Initialize and transform this many times (default: 1)")(
        "sync",
        value<bool>()->default_value(1),
        "Barrier after the upload so that the exchange does not wait for slower uploads of other ranks (default: "
        "true)")("header", value<bool>()->default_value(0), "Write runtime file header")(
        "transposed_out",
        value<bool>()->default_value(0),
        "Skip the final transpose and keep the result in (y_local, x) layout (default: false)");
    hpx::init_params init_args;
    init_args.desc_cmdline = desc_commandline;
    // run the entry point on every locality
    std::vector<std::string> cfg = { "hpx.run_hpx_main!=1" };
    init_args.cfg = cfg;
    return hpx::init(argc, argv, init_args);
}

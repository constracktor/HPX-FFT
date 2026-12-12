#include "hpxfft/3D/distributed/loop_gpu.hpp"  // for hpxfft::fft3D::distributed::loop_gpu::pencil
#include "hpxfft/util/create_dir.hpp"
#include <cmath>
#include <fstream>
#include <hpx/hpx_init.hpp>
#include <iostream>

// 3D pencil r2c FFT on several localities with one GPU each (cuFFT); the GPUs exchange hpx::thrust::device_vector rows
int hpx_main(hpx::program_options::variables_map &vm)
{
    const std::size_t me = hpx::get_locality_id();
    const std::size_t nl = hpx::get_num_localities(hpx::launch::sync);
    const std::string run_flag = vm["run"].as<std::string>();
    const bool print_header = vm["header"].as<bool>();
    const bool transposed_out = vm["transposed_out"].as<bool>();
    const int device = vm["device"].as<int>();
    const std::string transport_label = vm["transport_label"].as<std::string>();
    auto t = hpx::chrono::high_resolution_timer();
    const std::size_t nx = vm["nx"].as<std::size_t>(), ny = vm["ny"].as<std::size_t>(), nz = vm["nz"].as<std::size_t>();
    const std::size_t q = static_cast<std::size_t>(std::sqrt(double(nl)) + 0.5);
    const std::size_t dcz = nz / 2 + 1, nxl = nx / q, nyl = ny / q;
    if (q * q != nl || nxl * q != nx || nyl * q != ny)
    {
        if (me == 0)
        {
            std::cout << "the number of localities (" << nl << ") must be a square number q * q and nx (" << nx
                      << ") and ny (" << ny << ") divisible by q, ending program" << std::endl;
        }
        return hpx::finalize();
    }
    hpxfft::fft3D::distributed::loop_gpu::pencil::vector_3d values(
        nxl, nyl, 2 * dcz, hpxfft::fft3D::distributed::loop_gpu::pencil::vector_3d::uninitialized);
    for (std::size_t i = 0; i < nxl; ++i)
    {
        for (std::size_t j = 0; j < nyl; ++j)
        {
            for (std::size_t k = 0; k < 2 * dcz; ++k)
            {
                values(i, j, k) = k < nz ? double(k) : 0.0;
            }
        }
    }
    hpxfft::fft3D::distributed::loop_gpu::pencil fft_computer;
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
            values = hpxfft::fft3D::distributed::loop_gpu::pencil::vector_3d(
                nxl, nyl, 2 * dcz, hpxfft::fft3D::distributed::loop_gpu::pencil::vector_3d::uninitialized);
            for (std::size_t i = 0; i < nxl; ++i)
            {
                for (std::size_t j = 0; j < nyl; ++j)
                {
                    for (std::size_t k = 0; k < 2 * dcz; ++k)
                    {
                        values(i, j, k) = k < nz ? double(k) : 0.0;
                    }
                }
            }
        }
        start_total = t.now();
        fft_computer.initialize(std::move(values), run_flag, "estimate", nz, device);
        stop_init = t.now();
        values = fft_computer.fft_3d_r2c();
        stop_total = t.now();
        if (repeat > 1 && hpx::get_locality_id() == 0)  // one line per iteration, from locality 0 only
        {
            std::cout << "iteration;" << iteration << ";" << fft_computer.get_measurement("total") << ";"
                      << fft_computer.get_measurement("h2d") << ";" << fft_computer.get_measurement("d2h") << ";"
                      << fft_computer.get_measurement("sync") << std::endl;
        }
    }
    const auto total = stop_total - start_total, init = stop_init - start_total;
    // the measurements of the pencil class (it has no first_split / second_split: get_measurement would throw)
    const char *keys[] = { "total",       "h2d",        "first_fftw", "first_comm",  "second_fftw",
                           "second_comm", "third_fftw", "third_comm", "fourth_comm", "sync",
                           "d2h",         "plan",       "plan_flops" };
    std::cout << "\nLocality " << me << " - distributed 3D pencil GPU - " << run_flag << "\nTotal runtime : " << total
              << "\nInitialization: " << init;
    for (const char *k : keys)
    {
        std::cout << "\n" << k << ": " << fft_computer.get_measurement(k);
    }
    std::cout << std::endl;
    if (me == 0)
    {
        std::string runtime_file_path = "runtimes/runtimes_hpx_distributed_loop_gpu_3d_pencil.txt";
        hpxfft::util::create_parent_dir(runtime_file_path);
        std::ofstream runtime_file(runtime_file_path, std::ios_base::app);
        if (print_header)
        {
            runtime_file << "n_threads;n_x;n_y;n_z;n_localities;run_flag;transposed_out;total;initialization;";
            for (const char *k : keys)
            {
                runtime_file << (std::string(k) == "total" ? "fft_total" : k) << ";";
            }
            // appended after the old columns: readers of the old layout still find theirs in place
            runtime_file << "transport;\n";
        }
        runtime_file << hpx::get_os_thread_count() << ";" << nx << ";" << ny << ";" << nz << ";" << nl << ";"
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
    options_description desc;
    desc.add_options()("nx", value<std::size_t>()->default_value(8), "Total x dimension")(
        "ny", value<std::size_t>()->default_value(8), "y dimension")(
        "nz", value<std::size_t>()->default_value(8), "z dimension")(
        "run",
        value<std::string>()->default_value("mailbox"),
        "Exchange of the GPUs: mailbox (default), p2p or all_to_all (>= 3 localities per direction)")(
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
        "Keep the result in (y_local, z_local, x) layout (default: false)");
    hpx::init_params init_args;
    init_args.desc_cmdline = desc;
    // run the entry point on every locality
    std::vector<std::string> cfg = { "hpx.run_hpx_main!=1" };
    init_args.cfg = cfg;
    return hpx::init(argc, argv, init_args);
}

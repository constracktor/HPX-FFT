#include "hpxfft/2D/distributed/loop_gpu.hpp"  // for hpxfft::fft2D::distributed::loop_gpu
#include "hpxfft/util/create_dir.hpp"
#include <cuda_runtime.h>
#include <fstream>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/collectives.hpp>
#include <iostream>
#include <stdexcept>
#include <string>

// 2D r2c FFT on several localities with one GPU each, device resident: the data lives in a device buffer of the
// program (sized by layout().buffer_doubles), is written there by a kernel and transformed in place by
// fft_2d_r2c_device on a stream of the program; no host copies. One shape-only initialize, then --repeat transforms.

namespace
{
// the padded input rows: value j for the real values of a row, 0 in the padding (as the host example)
__global__ void fill_rows(double *data, std::size_t rows, std::size_t row_len, std::size_t ny)
{
    const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
    if (i < rows * row_len)
    {
        const std::size_t j = i % row_len;
        data[i] = j < ny ? double(j) : 0.0;
    }
}

void check(const cudaError_t e, const char *what)
{
    if (e != cudaSuccess)
    {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}
}  // namespace

int hpx_main(hpx::program_options::variables_map &vm)
{
    const std::size_t this_locality = hpx::get_locality_id();
    const std::size_t num_localities = hpx::get_num_localities(hpx::launch::sync);
    const std::string run_flag = vm["run"].as<std::string>();
    const std::string plan_flag = vm["plan"].as<std::string>();
    const bool print_header = vm["header"].as<bool>();
    const bool transposed_out = vm["transposed_out"].as<bool>();
    const int device = vm["device"].as<int>();
    const std::string transport_label = vm["transport_label"].as<std::string>();
    const std::size_t repeat = vm["repeat"].as<std::size_t>();
    auto t = hpx::chrono::high_resolution_timer();
    const std::size_t dim_c_x = vm["nx"].as<std::size_t>();
    const std::size_t dim_r_y = vm["ny"].as<std::size_t>();
    if (dim_c_x % num_localities != 0)
    {
        if (this_locality == 0)
        {
            std::cout << "nx (" << dim_c_x << ") must be divisible by the number of localities (" << num_localities
                      << "), ending program" << std::endl;
        }
        return hpx::finalize();
    }

    hpxfft::fft2D::distributed::loop_gpu fft_computer;
    fft_computer.set_transposed_output(transposed_out);
    const auto start_init = t.now();
    fft_computer.initialize(dim_c_x, dim_r_y, run_flag, plan_flag, device);
    const auto init = t.now() - start_init;
    const hpxfft::util::local_layout layout = fft_computer.layout();
    // the buffer and the stream of the program, on the device of the object (current after initialize)
    int current = 0;
    check(cudaGetDevice(&current), "cudaGetDevice");
    double *data = nullptr;
    check(cudaMalloc(&data, layout.buffer_doubles * sizeof(double)), "cudaMalloc");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    hpx::distributed::barrier barrier("hpxfft_example_2d_device_barrier");
    // every iteration is printed by locality 0 as "iteration;<i>;<total>;<h2d>;<d2h>;<sync>;<fft>" (seconds, the layout of the host
    // example with h2d = d2h = 0): sync is the barrier before the transform, fft the call of fft_2d_r2c_device until its
    // future is ready, total = sync + fft
    double total = 0.0, fft = 0.0;
    for (std::size_t iteration = 0; iteration < repeat; ++iteration)
    {
        // the input, written by a kernel (not timed); the waits below may resume this HPX thread on another worker
        // thread, whose current device may be another one
        check(cudaSetDevice(current), "cudaSetDevice");
        const std::size_t n = layout.in_rows * layout.in_row_len;
        fill_rows<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
            data, layout.in_rows, layout.in_row_len, dim_r_y);
        check(cudaGetLastError(), "fill_rows");
        check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        const auto start_sync = t.now();
        barrier.wait();
        const auto start_fft = t.now();
        // the wait may resume on a worker thread whose current device is another one: fft_2d_r2c_device sets its own
        fft_computer.fft_2d_r2c_device(data, layout.buffer_doubles, stream).get();
        const auto stop = t.now();
        fft = stop - start_fft;
        total = stop - start_sync;
        if (repeat > 1 && this_locality == 0)
        {
            std::cout << "iteration;" << iteration << ";" << total << ";0;0;" << start_fft - start_sync << ";" << fft
                      << std::endl;
        }
        if (repeat > 1)
        {
            // the time of every locality: the transform ends when the slowest one is done (max over the rankiter lines)
            std::cout << ("rankiter;" + std::to_string(this_locality) + ";" + std::to_string(iteration) + ";" + std::to_string(fft)
                          + "\n")
                      << std::flush;
        }
    }
    check(cudaSetDevice(current), "cudaSetDevice");
    check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    check(cudaFree(data), "cudaFree");

    std::cout << "\nLocality " << this_locality << " - distributed GPU, device resident - " << run_flag
              << "\nTotal runtime : " << total << "\nInitialization: " << init << "\nfft: " << fft
              << "\nplan: " << fft_computer.get_measurement("plan")
              << "\nbuffer_doubles: " << layout.buffer_doubles << std::endl;

    if (this_locality == 0)
    {
        std::string runtime_file_path = "runtimes/runtimes_hpx_distributed_loop_gpu_device.txt";
        hpxfft::util::create_parent_dir(runtime_file_path);
        std::ofstream runtime_file(runtime_file_path, std::ios_base::app);
        if (print_header)
        {
            runtime_file << "n_threads;n_x;n_y;n_localities;run_flag;transposed_out;total;initialization;fft;plan;"
                            "transport;\n";
        }
        runtime_file << hpx::get_os_thread_count() << ";" << dim_c_x << ";" << dim_r_y << ";" << num_localities << ";"
                     << run_flag << ";" << transposed_out << ";" << total << ";" << init << ";" << fft << ";"
                     << fft_computer.get_measurement("plan") << ";" << transport_label << ";\n";
    }
    return hpx::finalize();
}

int main(int argc, char *argv[])
{
    using namespace hpx::program_options;
    options_description desc_commandline;
    desc_commandline.add_options()("nx", value<std::size_t>()->default_value(8), "Total x dimension")(
        "ny", value<std::size_t>()->default_value(14), "Total y dimension")(
        "plan", value<std::string>()->default_value("estimate"), "Accepted for parity with the CPU examples (ignored)")(
        "run",
        value<std::string>()->default_value("mailbox"),
        "Exchange of the GPUs: mailbox (default), p2p or all_to_all (needs at least three localities)")(
        "device", value<int>()->default_value(-1), "CUDA device (default: SLURM_LOCALID modulo the devices)")(
        "transport_label",
        value<std::string>()->default_value("unknown"),
        "Name of the transport recorded in the runtime file (column transport; the program does not choose it)")(
        "repeat", value<std::size_t>()->default_value(1), "Transforms after the one initialize (default: 1)")(
        "sync",
        value<bool>()->default_value(1),
        "Accepted for parity with the host example: the device resident example always waits in a barrier before "
        "every transform (reported as sync)")("header", value<bool>()->default_value(0), "Write runtime file header")(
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

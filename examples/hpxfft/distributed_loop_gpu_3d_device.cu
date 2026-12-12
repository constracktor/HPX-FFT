#include "hpxfft/3D/distributed/loop_gpu.hpp"  // for hpxfft::fft3D::distributed::loop_gpu::slab, pencil_gpu
#include "hpxfft/util/create_dir.hpp"
#include <cmath>
#include <cuda_runtime.h>
#include <fstream>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/collectives.hpp>
#include <iostream>
#include <stdexcept>
#include <string>

// 3D r2c FFT on several localities with one GPU each, device resident: the data lives in a device buffer of the
// program (sized by layout().buffer_doubles), is written there by a kernel and transformed in place by
// fft_3d_r2c_device on a stream of the program; no host copies. One shape-only initialize, then --repeat transforms.
// Built twice: slab decomposition (hpxfft_distributed_loop_gpu_3d_slab_device) and, with HPXFFT_EXAMPLE_PENCIL, pencil
// decomposition (hpxfft_distributed_loop_gpu_3d_pencil_device).
#ifdef HPXFFT_EXAMPLE_PENCIL
using fft_class = hpxfft::fft3D::distributed::loop_gpu::pencil;
constexpr const char *kName = "pencil";
#else
using fft_class = hpxfft::fft3D::distributed::loop_gpu::slab;
constexpr const char *kName = "slab";
#endif

namespace
{
// the padded input rows: value k for the real values of a row, 0 in the padding (as the host examples)
__global__ void fill_rows(double *data, std::size_t rows, std::size_t row_len, std::size_t nz)
{
    const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
    if (i < rows * row_len)
    {
        const std::size_t k = i % row_len;
        data[i] = k < nz ? double(k) : 0.0;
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
    const std::size_t me = hpx::get_locality_id();
    const std::size_t nl = hpx::get_num_localities(hpx::launch::sync);
    const std::string run_flag = vm["run"].as<std::string>();
    const std::string plan_flag = vm["plan"].as<std::string>();
    const bool print_header = vm["header"].as<bool>();
    const bool transposed_out = vm["transposed_out"].as<bool>();
    const int device = vm["device"].as<int>();
    const std::string transport_label = vm["transport_label"].as<std::string>();
    const std::size_t repeat = vm["repeat"].as<std::size_t>();
    auto t = hpx::chrono::high_resolution_timer();
    const std::size_t nx = vm["nx"].as<std::size_t>(), ny = vm["ny"].as<std::size_t>(), nz = vm["nz"].as<std::size_t>();
#ifdef HPXFFT_EXAMPLE_PENCIL
    const std::size_t q = static_cast<std::size_t>(std::sqrt(double(nl)) + 0.5);
    if (q * q != nl || nx % q != 0 || ny % q != 0)
    {
        if (me == 0)
        {
            std::cout << "the number of localities (" << nl << ") must be a square number q * q and nx (" << nx
                      << ") and ny (" << ny << ") divisible by q, ending program" << std::endl;
        }
        return hpx::finalize();
    }
#else
    if (nx % nl != 0)
    {
        if (me == 0)
        {
            std::cout << "nx (" << nx << ") must be divisible by the number of localities (" << nl
                      << "), ending program" << std::endl;
        }
        return hpx::finalize();
    }
#endif

    fft_class fft_computer;
    fft_computer.set_transposed_output(transposed_out);
    const auto start_init = t.now();
    fft_computer.initialize(nx, ny, nz, run_flag, plan_flag, device);
    const auto init = t.now() - start_init;
    const hpxfft::util::local_layout layout = fft_computer.layout();
    // the buffer and the stream of the program, on the device of the object (current after initialize)
    int current = 0;
    check(cudaGetDevice(&current), "cudaGetDevice");
    double *data = nullptr;
    check(cudaMalloc(&data, layout.buffer_doubles * sizeof(double)), "cudaMalloc");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    hpx::distributed::barrier barrier(std::string("hpxfft_example_3d_device_barrier_") + kName);
    // every iteration is printed by locality 0 as "iteration;<i>;<total>;<h2d>;<d2h>;<sync>;<fft>" (seconds, the layout
    // of the host examples with h2d = d2h = 0): sync is the barrier before the transform, fft the call of
    // fft_3d_r2c_device until its future is ready, total = sync + fft
    double total = 0.0, fft = 0.0;
    for (std::size_t iteration = 0; iteration < repeat; ++iteration)
    {
        // the input, written by a kernel (not timed); the waits below may resume this HPX thread on another worker
        // thread, whose current device may be another one
        check(cudaSetDevice(current), "cudaSetDevice");
        const std::size_t n = layout.in_rows * layout.in_row_len;
        fill_rows<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
            data, layout.in_rows, layout.in_row_len, nz);
        check(cudaGetLastError(), "fill_rows");
        check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        const auto start_sync = t.now();
        barrier.wait();
        const auto start_fft = t.now();
        // fft_3d_r2c_device makes its device current itself
        fft_computer.fft_3d_r2c_device(data, layout.buffer_doubles, stream).get();
        const auto stop = t.now();
        fft = stop - start_fft;
        total = stop - start_sync;
        if (repeat > 1 && me == 0)
        {
            std::cout << "iteration;" << iteration << ";" << total << ";0;0;" << start_fft - start_sync << ";" << fft
                      << std::endl;
        }
        if (repeat > 1)
        {
            // the time of every locality: the transform ends when the slowest one is done (max over the rankiter lines)
            std::cout << ("rankiter;" + std::to_string(me) + ";" + std::to_string(iteration) + ";" + std::to_string(fft)
                          + "\n")
                      << std::flush;
        }
    }
    check(cudaSetDevice(current), "cudaSetDevice");
    check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    check(cudaFree(data), "cudaFree");

    std::cout << "\nLocality " << me << " - distributed 3D " << kName << " GPU, device resident - " << run_flag
              << "\nTotal runtime : " << total << "\nInitialization: " << init << "\nfft: " << fft << "\nplan: "
              << fft_computer.get_measurement("plan") << "\nbuffer_doubles: " << layout.buffer_doubles << std::endl;

    if (me == 0)
    {
        std::string runtime_file_path =
            std::string("runtimes/runtimes_hpx_distributed_loop_gpu_3d_") + kName + "_device.txt";
        hpxfft::util::create_parent_dir(runtime_file_path);
        std::ofstream runtime_file(runtime_file_path, std::ios_base::app);
        if (print_header)
        {
            runtime_file << "n_threads;n_x;n_y;n_z;n_localities;run_flag;transposed_out;total;initialization;fft;plan;"
                            "transport;\n";
        }
        runtime_file << hpx::get_os_thread_count() << ";" << nx << ";" << ny << ";" << nz << ";" << nl << ";"
                     << run_flag << ";" << transposed_out << ";" << total << ";" << init << ";" << fft << ";"
                     << fft_computer.get_measurement("plan") << ";" << transport_label << ";\n";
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
        "plan", value<std::string>()->default_value("estimate"), "Accepted for parity with the CPU examples (ignored)")(
        "run",
        value<std::string>()->default_value("mailbox"),
        "Exchange of the GPUs: mailbox (default), p2p or all_to_all (slab: >= 3 localities, pencil: >= 3 per "
        "direction)")(
        "device", value<int>()->default_value(-1), "CUDA device (default: SLURM_LOCALID modulo the devices)")(
        "transport_label",
        value<std::string>()->default_value("unknown"),
        "Name of the transport recorded in the runtime file (column transport; the program does not choose it)")(
        "repeat", value<std::size_t>()->default_value(1), "Transforms after the one initialize (default: 1)")(
        "sync",
        value<bool>()->default_value(1),
        "Accepted for parity with the host examples: the device resident example always waits in a barrier before "
        "every transform (reported as sync)")("header", value<bool>()->default_value(0), "Write runtime file header")(
        "transposed_out",
        value<bool>()->default_value(0),
        "Keep the result in the transposed layout: slab (y_local, z, x), pencil (y_local, z_local, x) (default: "
        "false)");
    hpx::init_params init_args;
    init_args.desc_cmdline = desc;
    // run the entry point on every locality
    std::vector<std::string> cfg = { "hpx.run_hpx_main!=1" };
    init_args.cfg = cfg;
    return hpx::init(argc, argv, init_args);
}

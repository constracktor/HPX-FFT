// heFFT (https://github.com/icl-utk-edu/heffte) reference: distributed 3D real-to-complex FFT with the FFTW backend.
//
// Same problem as fftw_mpi_omp_3d: N_X x N_Y x N_Z real values, N_Z is the contiguous dimension and is halved by the
// R2C transform (heFFT index 0 = Z, 1 = Y, 2 = X, r2c_direction 0), every row is initialized with 0, 1, ..., N_Z - 1.
//
// Decomposition (ndim, optional 7th argument, default 2):
//  - ndim 1, slab:   input split over X (one X slab per rank, as fftw_mpi_omp_3d), output split over Y,
//                    heFFT is told to use slabs for its internal reshapes (plan_options::use_pencils = false).
//  - ndim 2, pencil: p1 x p2 grid from MPI_Dims_create with p1 <= p2 (as p3dfft_mpi_omp); input Z pencils split
//                    over Y (p1) and X (p2), output X pencils split over Z (p1) and Y (p2).
//
// Threading: heFFT itself is not multithreaded on the CPU. Its packing, unpacking, the real-to-complex copies and
// the MPI reshapes run on one thread per rank. heFFT links libfftw3_omp but never calls fftw_init_threads(), so this
// example calls fftw_init_threads() and fftw_plan_with_nthreads(threads) before heFFT creates its FFTW plans: then
// only the batched 1D FFTs of FFTW use `threads` OpenMP threads. For a fair comparison run heFFT as it is designed,
// with one rank per core and threads = 1 (e.g. 48 ranks per buran node). n_threads in the runtime file is the
// number of FFTW threads per rank.
//
// Planning: heFFT 2.4 creates all its FFTW plans with FFTW_ESTIMATE (hard coded in heffte_backend_fftw.h) and has
// no option for measure/patient/exhaustive, so the plan argument cannot be mapped. Any other value than estimate
// prints a note and the runtime file records the plan that is really used, "estimate". FFTW wisdom is not used,
// because estimate does not measure. heFFT creates its FFTW plans lazily in the first forward() call, so the
// reported planning time is the fft3d_r2c constructor plus one warm-up forward().
#include "fftw3.h"
#include "first_touch.hpp"
#include "heffte.h"
#include "omp.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mpi.h>
#include <string>
#include <vector>

typedef double real;
typedef std::chrono::duration<real> duration;

int main(int argc, char *argv[])
{
    if (argc < 7)
    {
        std::cerr << "usage: " << argv[0] << " threads nx ny nz plan header [ndim]" << std::endl;
        return 1;
    }
    // output directory of the runtime file
    std::error_code dir_ec;
    std::filesystem::create_directories("runtimes", dir_ec);

    // nodes ranks  prog          threads N_X  N_Y  N_Z   plan  header ndim
    // srun   -N 2  -n 96 heffte_mpi_3d  1    512  512  512 estimate  0     2
    // mpirun       -n 4  heffte_mpi_3d  1      8   14   20 estimate  0
    ////////////////////////////////////////////////////////////////
    // Parameters
    int n_threads = std::stoi(argv[1]);
    const std::uint32_t dim_r_x = std::stoi(argv[2]);  // N_X
    const std::uint32_t dim_r_y = std::stoi(argv[3]);  // N_Y
    const std::uint32_t dim_r_z = std::stoi(argv[4]);  // N_Z
    const std::uint32_t dim_c_z = dim_r_z / 2 + 1;     // R2C halves the last (Z) dimension
    std::string plan_flag = argv[5];
    bool print_header = std::stoi(argv[6]);
    int ndim = argc > 7 ? std::stoi(argv[7]) : 2;  // 1: slab, 2: pencil
    // 1: the result has the layout of the input (X-split slabs / Z pencils), heFFT adds a final reshape; default 0
    bool same_layout = argc > 8 && std::stoi(argv[8]) != 0;
    // 9th argument: heFFT reshape algorithm alltoallv (default), alltoall, p2p_plined or p2p
    std::string algorithm = argc > 9 ? argv[9] : "alltoallv";
    if (algorithm != "alltoallv" && algorithm != "alltoall" && algorithm != "p2p_plined" && algorithm != "p2p")
    {
        std::cerr << "unknown heFFT reshape algorithm " << algorithm << std::endl;
        return 1;
    }

    ////////////////////////////////////////////////////////////////
    // Time measurement
    auto t = std::chrono::steady_clock();
    std::map<std::string, real> runtimes;

    ////////////////////////////////////////////////////////////////
    // MPI setup
    int provided;
    int rank, n_ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &n_ranks);

    if (plan_flag != "estimate" && rank == 0)
    {
        std::cout << "heFFT plans FFTW with FFTW_ESTIMATE only, plan " << plan_flag << " is not supported, using estimate"
                  << std::endl;
    }
    plan_flag = "estimate";

    ////////////////////////////////////////////////////////////////
    // Threading setup: only the 1D FFTs of FFTW are threaded (see above)
    omp_set_num_threads(n_threads);
    if (provided >= MPI_THREAD_FUNNELED && fftw_init_threads())
    {
        fftw_plan_with_nthreads(n_threads);
    }
    else
    {
        n_threads = 1;
    }

    // Scope the heFFT plan so that it is destroyed before MPI_Finalize()
    {
        ////////////////////////////////////////////////////////////////
        // Processor grid and boxes (heFFT index order: 0 = Z (contiguous), 1 = Y, 2 = X)
        int p1 = 1;
        int p2 = n_ranks;
        if (ndim != 1)
        {
            int pdims[2] = { 0, 0 };
            MPI_Dims_create(n_ranks, 2, pdims);
            p1 = std::min(pdims[0], pdims[1]);
            p2 = n_ranks / p1;
        }
        heffte::box3d<> real_world({ 0, 0, 0 }, { int(dim_r_z) - 1, int(dim_r_y) - 1, int(dim_r_x) - 1 });
        heffte::box3d<> complex_world({ 0, 0, 0 }, { int(dim_c_z) - 1, int(dim_r_y) - 1, int(dim_r_x) - 1 });
        std::array<int, 3> in_grid = { 1, p1, p2 };   // Z complete; slab: {1, 1, n_ranks}
        std::array<int, 3> out_grid = { p1, p2, 1 };  // X complete; slab: {1, n_ranks, 1}
        heffte::box3d<> inbox = heffte::split_world(real_world, in_grid)[rank];
        if (same_layout)
        {
            // r2c halves Z, so the result keeps the process grid of the input
            out_grid = in_grid;
        }
        heffte::box3d<> outbox = heffte::split_world(complex_world, out_grid)[rank];
        heffte::plan_options options = heffte::default_options<heffte::backend::fftw>();
        options.use_pencils = (ndim != 1);
        if (algorithm == "alltoall")
            options.algorithm = heffte::reshape_algorithm::alltoall;
        else if (algorithm == "p2p_plined")
            options.algorithm = heffte::reshape_algorithm::p2p_plined;
        else if (algorithm == "p2p")
            options.algorithm = heffte::reshape_algorithm::p2p;

        ////////////////////////////////////////////////////////////////
        // Plan creation (constructor + warm-up forward, which creates the FFTW plans)
        MPI_Barrier(comm);
        auto start_plan_r2c = t.now();
        heffte::fft3d_r2c<heffte::backend::fftw> fft(inbox, outbox, 0, comm, options);
        // allocated without zero-filling; the pages are touched by the threads below and by heFFT
        std::vector<real, first_touch::default_init_allocator<real>> input(fft.size_inbox());
        std::vector<std::complex<real>, first_touch::default_init_allocator<std::complex<real>>> output(
            fft.size_outbox());
        std::vector<std::complex<real>, first_touch::default_init_allocator<std::complex<real>>> workspace(
            fft.size_workspace());
        const std::size_t size_z = inbox.size[0];
        const std::size_t size_y = inbox.size[1];
        const std::size_t size_x = inbox.size[2];
        auto initialize = [&]()
        {
            // row-wise from 0 in Z; every thread touches a block of X planes
            first_touch::for_each_row_block(
                size_x,
                n_threads,
                [&](std::size_t i_begin, std::size_t i_end)
                {
                    for (std::size_t i = i_begin; i < i_end; ++i)
                    {
                        for (std::size_t j = 0; j < size_y; ++j)
                        {
                            for (std::size_t k = 0; k < size_z; ++k)
                            {
                                input[(i * size_y + j) * size_z + k] = real(inbox.low[0] + k);
                            }
                        }
                    }
                });
        };
        initialize();
        fft.forward(input.data(), output.data(), workspace.data());
        MPI_Barrier(comm);
        auto stop_plan_r2c = t.now();
        runtimes["plan_heffte_r2c"] = duration(stop_plan_r2c - start_plan_r2c).count();

        ////////////////////////////////////////////////////////////////
        // Initialization
        initialize();

        ////////////////////////////////////////////////////////////////
        // Computation
        MPI_Barrier(comm);
        auto start_r2c = t.now();
        fft.forward(input.data(), output.data(), workspace.data());
        MPI_Barrier(comm);
        auto stop_r2c = t.now();
        runtimes["heffte_r2c"] = duration(stop_r2c - start_r2c).count();

        ////////////////////////////////////////////////////////////////
        // Postprocessing
        if (rank == 0)
        {
            std::cout << "heFFT 3D R2C with MPI (FFTW backend):" << "\n MPI ranks      = " << n_ranks
                      << "\n FFTW threads   = " << n_threads << "\n proc grid      = " << p1 << " x " << p2
                      << (ndim == 1 ? " (slab)" : " (pencil)") << "\n plan_r2c       = " << runtimes["plan_heffte_r2c"]
                      << "\n heffte_3d_r2c  = " << runtimes["heffte_r2c"] << std::endl;

            std::ofstream runtime_file;
            runtime_file.open("runtimes/runtimes_heffte_mpi_3d.txt", std::ios_base::app);
            if (print_header)
            {
                runtime_file << "n_ranks;n_threads;n_x;n_y;n_z;plan;ndim;planning;heffte_3d_r2c;algorithm;same_layout;\n";
            }
            runtime_file << n_ranks << ";" << n_threads << ";" << dim_r_x << ";" << dim_r_y << ";" << dim_r_z << ";"
                         << plan_flag << ";" << ndim << ";" << runtimes["plan_heffte_r2c"] << ";"
                         << runtimes["heffte_r2c"] << ";" << algorithm << ";" << same_layout << ";\n";
            runtime_file.close();
        }
    }  // end heFFT scope

    ////////////////////////////////////////////////////////////////
    // Cleanup
    fftw_cleanup_threads();
    MPI_Finalize();

    return 0;
}

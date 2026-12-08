// heFFT (https://github.com/icl-utk-edu/heffte) reference: distributed 2D real-to-complex FFT with the FFTW backend.
//
// Same problem as fftw_mpi_omp_2d: N_X x N_Y real values, N_Y is the contiguous dimension and is halved by the R2C
// transform, every row is initialized with 0, 1, ..., N_Y - 1.
//
// heFFT has no separate 2D class: heffte::fft2d_r2c is an alias of fft3d_r2c and heffte::box2d an alias of box3d,
// a 2D problem is a 3D box with one dimension of size 1 (heFFT index 0 = Y (contiguous), 1 = X, 2 = size 1,
// r2c_direction 0).
//
// Decomposition: slab, as fftw_mpi_omp_2d. The input is split over X (a block of rows per rank), the output over Y.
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
// reported planning time is the fft2d_r2c constructor plus one warm-up forward().
#include "fftw3.h"
#include "first_touch.hpp"
#include "heffte.h"
#include "omp.h"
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
    if (argc < 6)
    {
        std::cerr << "usage: " << argv[0] << " threads nx ny plan header" << std::endl;
        return 1;
    }
    // output directory of the runtime file
    std::error_code dir_ec;
    std::filesystem::create_directories("runtimes", dir_ec);

    // nodes ranks  prog          threads N_X    N_Y     plan  header
    // srun   -N 2  -n 96 heffte_mpi_2d  1   16384  16384 estimate  0
    // mpirun       -n 4  heffte_mpi_2d  1       8     14 estimate  0
    ////////////////////////////////////////////////////////////////
    // Parameters
    int n_threads = std::stoi(argv[1]);
    const std::uint32_t dim_r_x = std::stoi(argv[2]);  // N_X
    const std::uint32_t dim_r_y = std::stoi(argv[3]);  // N_Y
    const std::uint32_t dim_c_y = dim_r_y / 2 + 1;     // R2C halves the last (Y) dimension
    std::string plan_flag = argv[4];
    bool print_header = std::stoi(argv[5]);
    // 6th argument: 1 = the result has the layout of the input (rows of X), heFFT adds a final reshape; default 0 (the
    // result is split over Y). 7th argument: reshape algorithm alltoallv (heFFT default), alltoall, p2p_plined or p2p
    const bool same_layout = argc > 6 && std::stoi(argv[6]) != 0;
    const std::string algorithm = argc > 7 ? argv[7] : "alltoallv";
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
        // Slab boxes (heFFT index order: 0 = Y (contiguous), 1 = X, 2 = size 1)
        heffte::box2d<> real_world({ 0, 0, 0 }, { int(dim_r_y) - 1, int(dim_r_x) - 1, 0 });
        heffte::box2d<> complex_world({ 0, 0, 0 }, { int(dim_c_y) - 1, int(dim_r_x) - 1, 0 });
        heffte::box2d<> inbox = heffte::split_world(real_world, { 1, n_ranks, 1 })[rank];      // rows of X
        heffte::box2d<> outbox =
            heffte::split_world(complex_world, same_layout ? std::array<int, 3>{ 1, n_ranks, 1 } : std::array<int, 3>{ n_ranks, 1, 1 })[rank];  // columns of Y, rows of X with same_layout
        heffte::plan_options options = heffte::default_options<heffte::backend::fftw>();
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
        heffte::fft2d_r2c<heffte::backend::fftw> fft(inbox, outbox, 0, comm, options);
        // allocated without zero-filling; the pages are touched by the threads below and by heFFT
        std::vector<real, first_touch::default_init_allocator<real>> input(fft.size_inbox());
        std::vector<std::complex<real>, first_touch::default_init_allocator<std::complex<real>>> output(
            fft.size_outbox());
        std::vector<std::complex<real>, first_touch::default_init_allocator<std::complex<real>>> workspace(
            fft.size_workspace());
        const std::size_t size_y = inbox.size[0];
        const std::size_t size_x = inbox.size[1];
        auto initialize = [&]()
        {
            // row-wise from 0 in Y; every thread touches a block of rows
            first_touch::for_each_row_block(
                size_x,
                n_threads,
                [&](std::size_t i_begin, std::size_t i_end)
                {
                    for (std::size_t i = i_begin; i < i_end; ++i)
                    {
                        for (std::size_t j = 0; j < size_y; ++j)
                        {
                            input[i * size_y + j] = real(j);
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
            std::cout << "heFFT 2D R2C with MPI (FFTW backend):" << "\n MPI ranks      = " << n_ranks
                      << "\n FFTW threads   = " << n_threads << "\n plan_r2c       = " << runtimes["plan_heffte_r2c"]
                      << "\n heffte_2d_r2c  = " << runtimes["heffte_r2c"] << std::endl;

            std::ofstream runtime_file;
            runtime_file.open("runtimes/runtimes_heffte_mpi_2d.txt", std::ios_base::app);
            if (print_header)
            {
                runtime_file << "n_ranks;n_threads;n_x;n_y;plan;planning;heffte_2d_r2c;algorithm;same_layout;\n";
            }
            runtime_file << n_ranks << ";" << n_threads << ";" << dim_r_x << ";" << dim_r_y << ";" << plan_flag << ";"
                         << runtimes["plan_heffte_r2c"] << ";" << runtimes["heffte_r2c"] << ";" << algorithm << ";" << same_layout
                         << ";\n";
            runtime_file.close();
        }
    }  // end heFFT scope

    ////////////////////////////////////////////////////////////////
    // Cleanup
    fftw_cleanup_threads();
    MPI_Finalize();

    return 0;
}

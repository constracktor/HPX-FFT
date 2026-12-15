#include "fftw3-mpi.h"
#include "first_touch.hpp"
#include "omp.h"
#include "wisdom_mpi.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>

typedef double real;
typedef std::vector<real, first_touch::default_init_allocator<real>> vector;
typedef std::chrono::duration<real> duration;

int main(int argc, char *argv[])
{
    if (argc < 7)
    {
        std::cerr << "usage: " << argv[0] << " threads nx ny nz plan header [wisdom_file]" << std::endl;
        return 1;
    }
    // output directories of the runtime and plan files
    std::error_code dir_ec;
    std::filesystem::create_directories("runtimes", dir_ec);
    std::filesystem::create_directories("plans", dir_ec);

    // nodes ranks  prog         threads N_X  N_Y  N_Z   plan  header
    // srun   -N 2  -n 4 fftw_mpi_omp_3d   4     8   14   20  estimate  0
    // mpirun       -n 4 fftw_mpi_omp_3d   4     8   14   20  estimate  0
    ////////////////////////////////////////////////////////////////
    // Parameters and Data Structures
    int n_threads = std::stoi(argv[1]);
    bool print_header = std::stoi(argv[6]);
    std::string wisdom_file = argc > 7 ? argv[7] : "";
    // 8th argument: 1 = the result stays transposed (FFTW_MPI_TRANSPOSED_OUT, one global transpose less), default 0
    const bool transposed_out = argc > 8 && std::stoi(argv[8]) != 0;
    // FFT dimension parameters
    const std::uint32_t dim_c_x = std::stoi(argv[2]);  // N_X;
    const std::uint32_t dim_c_y = std::stoi(argv[3]);  // N_Y;
    const std::uint32_t dim_r_z = std::stoi(argv[4]);  // N_Z;
    const std::uint32_t dim_c_z = dim_r_z / 2 + 1;
    // FFTW plans
    std::string plan_flag = argv[5];
    unsigned FFTW_PLAN_FLAG = FFTW_ESTIMATE;
    if (plan_flag == "measure")
    {
        FFTW_PLAN_FLAG = FFTW_MEASURE;
    }
    else if (plan_flag == "patient")
    {
        FFTW_PLAN_FLAG = FFTW_PATIENT;
    }
    else if (plan_flag == "exhaustive")
    {
        FFTW_PLAN_FLAG = FFTW_EXHAUSTIVE;
    }

    ////////////////////////////////////////////////////////////////
    // Time measurement
    auto t = std::chrono::steady_clock();
    std::map<std::string, real> runtimes;

    ////////////////////////////////////////////////////////////////
    // MPI setup
    int threads_ok, provided;
    int rank, n_ranks;
    // check MPI threading support
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    threads_ok = provided >= MPI_THREAD_FUNNELED;
    // setup communicator
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &n_ranks);

    ////////////////////////////////////////////////////////////////
    // FFTW MPI+X setup
    std::ptrdiff_t size_local, local_n0, local_0_start;
    if (threads_ok)
    {
        threads_ok = fftw_init_threads();
    }
    fftw_mpi_init();
    omp_set_num_threads(n_threads);
    if (threads_ok)
    {
        fftw_plan_with_nthreads(n_threads);
    }
    // get local data size and allocate
    std::ptrdiff_t local_n1, local_1_start;
    size_local = transposed_out ? fftw_mpi_local_size_3d_transposed(
                                      dim_c_x, dim_c_y, dim_r_z, comm, &local_n0, &local_0_start, &local_n1, &local_1_start)
                                : fftw_mpi_local_size_3d(dim_c_x, dim_c_y, dim_r_z, comm, &local_n0, &local_0_start);
    vector input(2 * size_local);

    ////////////////////////////////////////////////////////////////
    // FFTW plan
    MPI_Barrier(comm);
    wisdom_file = fftw_wisdom::file_name(
        wisdom_file, transposed_out ? "fftw_mpi_omp_3d_t" : "fftw_mpi_omp_3d", plan_flag, { dim_c_x, dim_c_y, dim_r_z }, n_ranks, n_threads);
    if (!wisdom_file.empty())
    {
        fftw_wisdom::import_mpi(wisdom_file, comm);
    }
    auto start_plan_fftw_r2c = t.now();
    fftw_plan plan_r2c_3d = fftw_mpi_plan_dft_r2c_3d(
        dim_c_x, dim_c_y, dim_r_z, input.data(), reinterpret_cast<fftw_complex *>(input.data()), comm,
        FFTW_PLAN_FLAG | (transposed_out ? FFTW_MPI_TRANSPOSED_OUT : 0));
    MPI_Barrier(comm);
    auto stop_plan_fftw_r2c = t.now();
    runtimes["plan_fftw_r2c"] = duration(stop_plan_fftw_r2c - start_plan_fftw_r2c).count();
    if (!wisdom_file.empty())
    {
        fftw_wisdom::export_mpi(wisdom_file, comm);
    }

    ////////////////////////////////////////////////////////////////
    // Initialization
    // initialize row-wise from 0 with complex spacers at the end; every thread touches the rows it transforms
    auto init_input = [&]()
    {
    first_touch::for_each_row_block(
        std::size_t(local_n0),
        n_threads,
        [&](std::size_t i_begin, std::size_t i_end)
        {
            for (std::size_t i = i_begin; i < i_end; ++i)
            {
                for (std::size_t j = 0; j < dim_c_y; ++j)
                {
                    const std::size_t row = std::size_t(2 * dim_c_z) * i * dim_c_y + std::size_t(2 * dim_c_z) * j;
                    for (std::size_t k = 0; k < dim_r_z; ++k)
                    {
                        input[row + k] = k;
                    }
                    // zero the padding of the row (2 * (n / 2 + 1) values in the last dimension)
                    for (std::size_t k = dim_r_z; k < std::size_t(2 * dim_c_z); ++k)
                    {
                        input[row + k] = 0.0;
                    }
                }
            }
        });
    };

    ////////////////////////////////////////////////////////////////
    // Warm-up
    // untimed executes (environment variable FFTW_WARMUP, default 1): the first execute of a plan also sets up the
    // network connections and touches fresh buffers. The in-place transform overwrites the input, so it is
    // initialized again before every execute.
    int warmup = 1;
    if (const char *w = std::getenv("FFTW_WARMUP"))
    {
        warmup = std::max(0, std::atoi(w));
    }
    init_input();
    for (int w = 0; w < warmup; ++w)
    {
        MPI_Barrier(comm);
        fftw_execute(plan_r2c_3d);
        MPI_Barrier(comm);
        init_input();
    }

    ////////////////////////////////////////////////////////////////
    // Computation
    MPI_Barrier(comm);
    auto start_fftw_r2c = t.now();
    fftw_execute(plan_r2c_3d);
    MPI_Barrier(comm);
    auto stop_fftw_r2c = t.now();
    runtimes["total_fftw_r2c"] = duration(stop_fftw_r2c - start_fftw_r2c).count();

    ////////////////////////////////////////////////////////////////
    // Postprocessing
    if (rank == 0)
    {
        // get plan info
        double plan_flops;
        if (n_ranks == 1)
        {
            double add, mul, fma;
            fftw_flops(plan_r2c_3d, &add, &mul, &fma);
            plan_flops = add + mul + fma;
        }
        else
        {
            plan_flops = 0;
        }
        // print runtimes
        std::cout << "FFTW 3D with MPI + OpenMP:" << "\n MPI ranks      = " << n_ranks
                  << "\n OpenMP threads = " << n_threads << "\n plan_r2c       = " << runtimes["plan_fftw_r2c"]
                  << "\n fftw_3d_r2c    = " << runtimes["total_fftw_r2c"] << "\n plan flops     = " << plan_flops
                  << std::endl;
        // store runtime and plan info
        std::ofstream runtime_file;
        runtime_file.open(transposed_out ? "runtimes/runtimes_mpi_omp_3d_t.txt" : "runtimes/runtimes_mpi_omp_3d.txt", std::ios_base::app);
        if (print_header)
        {
            runtime_file << "n_ranks;n_threads;n_x;n_y;n_z;plan;" << "planning;fftw_3d_r2c;plan_flops;\n";
        }
        runtime_file << n_ranks << ";" << n_threads << ";" << dim_c_x << ";" << dim_c_y << ";" << dim_r_z << ";"
                     << plan_flag << ";" << runtimes["plan_fftw_r2c"] << ";" << runtimes["total_fftw_r2c"] << ";"
                     << plan_flops << ";\n";
        runtime_file.close();

        // store plan info
        std::ofstream plan_info_file;
        plan_info_file.open("plans/plan_mpi_omp_3d.txt", std::ios_base::app);
        plan_info_file << "n_ranks;n_threads;n_x;n_y;n_z;plan;" << "planning;fftw_3d_r2c;plan_flops;\n"
                       << n_ranks << ";" << n_threads << ";" << dim_c_x << ";" << dim_c_y << ";" << dim_r_z << ";"
                       << plan_flag << ";" << runtimes["plan_fftw_r2c"] << ";" << runtimes["total_fftw_r2c"] << ";"
                       << plan_flops << ";\n";
        plan_info_file.close();
        // store plan
        FILE *plan_file = fopen("plans/plan_mpi_omp_3d.txt", "a");
        fprintf(plan_file, "FFTW r2c 2D plan:\n");
        fftw_fprint_plan(plan_r2c_3d, plan_file);
        fprintf(plan_file, "\n\n");
        fclose(plan_file);
    }

    ////////////////////////////////////////////////////////////////
    // Cleanup
    // FFTW cleanup
    fftw_destroy_plan(plan_r2c_3d);
    fftw_cleanup_threads();
    fftw_mpi_cleanup();
    // MPI cleanup
    MPI_Finalize();

    return 0;
}

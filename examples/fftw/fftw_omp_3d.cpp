#include "fftw3.h"
#include "first_touch.hpp"
#include "omp.h"
#include "wisdom.hpp"
#include <chrono>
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

// debug helper
// void print_real(const std::vector<real>& input,
//                 int dim_x,
//                 int dim_y,
//                 int scaling = 0)
// {
//     real factor = 1.0;
//     if (scaling > 0)
//     {
//         factor = factor / (scaling * dim_x * dim_y);
//     }
//     for(int i=0; i<dim_x; ++i)
//     {
//         for(int j=0; j<dim_y + 2; ++j)
//         {
//             std::cout << input[(dim_y+2)*i + j] * factor << " ";
//         }
//         std::cout << std::endl;
//     }
//     std::cout << std::endl;
// }

// void print_complex(const std::vector<real>& input,
//                    int dim_x,
//                    int dim_y)
// {
//     for(int i=0; i<dim_x; ++i)
//     {
//         for(int j=0; j<dim_y + 2; j=j+2)
//         {
//             std::cout << "(" << input[(dim_y+2)*i + j] << " " << input[(dim_y+2)*i + j +1]  << ")";
//         }
//         std::cout << std::endl;
//     }
//     std::cout << std::endl;
// }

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

    // threads  N_X N_Y N_Z  plan     header
    // fftw_omp   1      8  14  20  estimate    0
    ////////////////////////////////////////////////////////////////
    // Parameters and Data Structures
    int n_threads = std::stoi(argv[1]);
    bool print_header = std::stoi(argv[6]);
    std::string wisdom_file = argc > 7 ? argv[7] : "";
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
    // OpenMP thread setup
    fftw_init_threads();
    omp_set_num_threads(n_threads);
    fftw_plan_with_nthreads(n_threads);

    ////////////////////////////////////////////////////////////////
    // FFTW plan
    vector input(std::size_t(2) * dim_c_x * dim_c_y * dim_c_z);
    wisdom_file =
        fftw_wisdom::file_name(wisdom_file, "fftw_omp_3d", plan_flag, { dim_c_x, dim_c_y, dim_r_z }, 1, n_threads);
    if (!wisdom_file.empty() && !fftw_wisdom::import_file(wisdom_file))
    {
        std::cout << "No FFTW wisdom imported from " << wisdom_file << "\n";
    }
    auto start_plan_fftw_r2c = t.now();
    fftw_plan plan_r2c_3d = fftw_plan_dft_r2c_3d(
        dim_c_x, dim_c_y, dim_r_z, input.data(), reinterpret_cast<fftw_complex *>(input.data()), FFTW_PLAN_FLAG);
    auto stop_plan_fftw_r2c = t.now();
    runtimes["plan_fftw_r2c"] = duration(stop_plan_fftw_r2c - start_plan_fftw_r2c).count();
    if (!wisdom_file.empty())
    {
        fftw_wisdom::export_file(wisdom_file);
    }

    ////////////////////////////////////////////////////////////////
    // Initialization
    // initialize row-wise from 0 with complex spacers at the end; every thread touches the rows it transforms
    first_touch::for_each_row_block(
        std::size_t(dim_c_x),
        n_threads,
        [&](std::size_t i_begin, std::size_t i_end)
        {
            for (std::size_t i = i_begin; i < i_end; ++i)
            {
                for (std::size_t j = 0; j < dim_c_y; ++j)
                {
                    const std::size_t row = std::size_t(dim_r_z + 2) * i * dim_c_y + std::size_t(dim_r_z + 2) * j;
                    for (std::size_t k = 0; k < dim_r_z; ++k)
                    {
                        input[row + k] = k;
                    }
                    input[row + dim_r_z] = 0.0;
                    input[row + dim_r_z + 1] = 0.0;
                }
            }
        });
    // print_real(input, dim_c_x, dim_r_y, 0);

    ////////////////////////////////////////////////////////////////
    // Computation
    auto start_fftw_r2c = t.now();
    fftw_execute(plan_r2c_3d);
    auto stop_fftw_r2c = t.now();
    runtimes["total_fftw_r2c"] = duration(stop_fftw_r2c - start_fftw_r2c).count();
    // print_complex(input, dim_c_x, dim_r_y);

    ////////////////////////////////////////////////////////////////
    // Postprocessing
    // get plan info
    double add, mul, fma;
    fftw_flops(plan_r2c_3d, &add, &mul, &fma);
    const double plan_flops = add + mul + fma;
    // print runtimes
    std::cout << "FFTW 3D with OpenMP shared:" << "\n OpenMP threads = " << n_threads << "\n plan_r2c       = "
              << runtimes["plan_fftw_r2c"] << "\n fftw_3d_r2c    = " << runtimes["total_fftw_r2c"]
              << "\n plan flops     = " << plan_flops << std::endl;
    // store runtime and plan info
    std::ofstream runtime_file;
    runtime_file.open("runtimes/runtimes_fftw_omp_3d.txt", std::ios_base::app);
    if (print_header)
    {
        runtime_file << "n_threads;n_x;n_y;n_z;plan;" << "planning;fftw_3d_r2c;plan_flops;\n";
    }
    runtime_file << n_threads << ";" << dim_c_x << ";" << dim_c_y << ";" << dim_r_z << ";" << plan_flag << ";"
                 << runtimes["plan_fftw_r2c"] << ";" << runtimes["total_fftw_r2c"] << ";" << plan_flops << ";\n";
    runtime_file.close();

    // store plan info
    std::ofstream plan_info_file;
    plan_info_file.open("plans/plan_fftw_omp_3d.txt", std::ios_base::app);
    plan_info_file << "n_threads;n_x;n_y;n_z;plan;" << "planning;fftw_3d_r2c;plan_flops;\n"
                   << n_threads << ";" << dim_c_x << ";" << dim_c_y << ";" << dim_r_z << ";" << plan_flag << ";"
                   << runtimes["plan_fftw_r2c"] << ";" << runtimes["total_fftw_r2c"] << ";" << plan_flops << ";\n";
    plan_info_file.close();
    // store plan (produces segfault if dir does not exist)
    FILE *plan_file = fopen("plans/plan_fftw_omp_3d.txt", "a");
    fprintf(plan_file, "FFTW r2c 3D plan:\n");
    fftw_fprint_plan(plan_r2c_3d, plan_file);
    fprintf(plan_file, "\n\n");
    fclose(plan_file);

    ////////////////////////////////////////////////////////////////
    // Cleanup
    fftw_destroy_plan(plan_r2c_3d);
    fftw_cleanup_threads();

    return 0;
}

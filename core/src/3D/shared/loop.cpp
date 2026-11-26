#include "../../../include/hpxfft/3D/shared/loop.hpp"

#include "../../../include/hpxfft/util/transform_guard.hpp"
#include <stdexcept>

void hpxfft::fft3D::shared::loop::initialize(vector_3d values_vec, const std::string PLAN_FLAG, const std::size_t nz)
{
    initialize_strided(std::move(values_vec), PLAN_FLAG, nz, "the 3D shared loop");
}

// 3D FFT algorithm: r2c transforms of the z-rows, then c2c transforms along y and along x, all in place. There are no
// permutations: the y and x transforms read and write strided data through FFTW's buffered plans (see c2c_many).
hpxfft::fft3D::shared::vector_3d hpxfft::fft3D::shared::loop::fft_3d_r2c_par()
{
    hpxfft::util::begin_transform(ready_, "fft_3d_r2c_par of the 3D shared loop");
    /////////////////////////////////////////////////////////////////
    // first dimension
    auto start_total = t_.now();
    hpx::experimental::for_loop(
        hpx::execution::par,
        0,
        dim_c_x_,
        [&](auto i)
        {
            for (std::size_t j = 0; j < dim_c_y_; ++j)
            {
                // 1D FFT r2c in z-direction
                fft_1d_r2c_inplace(i, j);
            }
        });
    // second dimension
    auto start_second_fft = t_.now();
    hpx::experimental::for_loop(
        hpx::execution::par,
        0,
        dim_c_x_,
        [&](auto i)
        {
            // 1D FFT c2c in y-direction
            fft_c2c_y_slice_inplace(i);
        });
    // third dimension
    auto start_third_fft = t_.now();
    hpx::experimental::for_loop(
        hpx::execution::par,
        0,
        dim_c_y_,
        [&](auto j)
        {
            // 1D FFT c2c in x-direction
            fft_c2c_x_slice_inplace(j);
        });
    auto stop_total = t_.now();
    ////////////////////////////////////////////////////////////////
    // additional runtimes (the permutations of the other variants do not exist here)
    measurements_["total"] = stop_total - start_total;
    measurements_["first_fftw"] = start_second_fft - start_total;
    measurements_["first_permute"] = 0.0;
    measurements_["second_fftw"] = start_third_fft - start_second_fft;
    measurements_["second_permute"] = 0.0;
    measurements_["third_fftw"] = stop_total - start_third_fft;
    measurements_["third_permute"] = 0.0;
    ///////////////////////////////////////////////////////////////
    return std::move(values_vec_);
}

hpxfft::fft3D::shared::vector_3d hpxfft::fft3D::shared::loop::fft_3d_r2c_seq()
{
    hpxfft::util::begin_transform(ready_, "fft_3d_r2c_seq of the 3D shared loop");
    /////////////////////////////////////////////////////////////////
    // first dimension
    auto start_total = t_.now();
    for (std::size_t i = 0; i < dim_c_x_; ++i)
    {
        for (std::size_t j = 0; j < dim_c_y_; ++j)
        {
            // 1D FFT r2c in z-direction
            fft_1d_r2c_inplace(i, j);
        }
    }
    // second dimension
    auto start_second_fft = t_.now();
    for (std::size_t i = 0; i < dim_c_x_; ++i)
    {
        // 1D FFT c2c in y-direction
        fft_c2c_y_slice_inplace(i);
    }
    // third dimension
    auto start_third_fft = t_.now();
    for (std::size_t j = 0; j < dim_c_y_; ++j)
    {
        // 1D FFT c2c in x-direction
        fft_c2c_x_slice_inplace(j);
    }
    auto stop_total = t_.now();
    ////////////////////////////////////////////////////////////////
    // additional runtimes
    measurements_["total"] = stop_total - start_total;
    measurements_["first_fftw"] = start_second_fft - start_total;
    measurements_["first_permute"] = 0.0;
    measurements_["second_fftw"] = start_third_fft - start_second_fft;
    measurements_["second_permute"] = 0.0;
    measurements_["third_fftw"] = stop_total - start_third_fft;
    measurements_["third_permute"] = 0.0;
    ///////////////////////////////////////////////////////////////
    return std::move(values_vec_);
}

void hpxfft::fft3D::shared::loop::write_plans_to_file(std::string file_path)
{
    // Open file
    FILE *file_name = fopen(file_path.c_str(), "a");
    if (!file_name)
    {
        throw std::runtime_error("Failed to open file: " + file_path);
    }
    write_strided_plans(file_name);
    // Close file
    fclose(file_name);
}

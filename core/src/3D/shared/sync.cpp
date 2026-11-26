#include "../../../include/hpxfft/3D/shared/sync.hpp"

#include "../../../include/hpxfft/util/transform_guard.hpp"

void hpxfft::fft3D::shared::sync::initialize(vector_3d values_vec, const std::string PLAN_FLAG, const std::size_t nz)
{
    initialize_strided(std::move(values_vec), PLAN_FLAG, nz, "the 3D shared sync");
    // resize futures
    fft_z_r2c_futures_.resize(dim_c_x_ * dim_c_y_);
    fft_y_c2c_futures_.resize(dim_c_x_);
    fft_x_c2c_futures_.resize(dim_c_y_);
}

// wrapper for fft_1d_r2c_inplace to use with hpx::async
void hpxfft::fft3D::shared::sync::fft_1d_r2c_inplace_wrapper(sync *th, const std::size_t i, const std::size_t j)
{
    th->fft_1d_r2c_inplace(i, j);
}

void hpxfft::fft3D::shared::sync::fft_c2c_y_slice_wrapper(sync *th, const std::size_t i)
{
    th->fft_c2c_y_slice_inplace(i);
}

void hpxfft::fft3D::shared::sync::fft_c2c_x_slice_wrapper(sync *th, const std::size_t j)
{
    th->fft_c2c_x_slice_inplace(j);
}

// 3D FFT algorithm: r2c transforms of the z-rows, then c2c transforms along y and along x, all in place. There are no
// permutations: the y and x transforms read and write strided data through FFTW's buffered plans (see c2c_many).
hpxfft::fft3D::shared::vector_3d hpxfft::fft3D::shared::sync::fft_3d_r2c()
{
    hpxfft::util::begin_transform(ready_, "fft_3d_r2c of the 3D shared sync");
    auto start_total = t_.now();

    /////////////////////////////////////////////////////////////////
    // First dimension (Z)
    for (std::size_t i = 0; i < dim_c_x_; ++i)
    {
        for (std::size_t j = 0; j < dim_c_y_; ++j)
        {
            fft_z_r2c_futures_[i * dim_c_y_ + j] = hpx::async(&fft_1d_r2c_inplace_wrapper, this, i, j);
        }
    }
    hpx::wait_all(fft_z_r2c_futures_);
    auto start_second_fft = t_.now();

    /////////////////////////////////////////////////////////////////
    // Second dimension (Y)
    for (std::size_t i = 0; i < dim_c_x_; ++i)
    {
        fft_y_c2c_futures_[i] = hpx::async(&fft_c2c_y_slice_wrapper, this, i);
    }
    hpx::wait_all(fft_y_c2c_futures_);
    auto start_third_fft = t_.now();

    /////////////////////////////////////////////////////////////////
    // Third dimension (X)
    for (std::size_t j = 0; j < dim_c_y_; ++j)
    {
        fft_x_c2c_futures_[j] = hpx::async(&fft_c2c_x_slice_wrapper, this, j);
    }
    hpx::wait_all(fft_x_c2c_futures_);
    auto stop_total = t_.now();
    ////////////////////////////////////////////////////////////////
    // additional runtimes (there are no permutations)
    measurements_["total"] = stop_total - start_total;
    measurements_["first_fftw"] = start_second_fft - start_total;
    measurements_["first_permute"] = 0.0;
    measurements_["second_fftw"] = start_third_fft - start_second_fft;
    measurements_["second_permute"] = 0.0;
    measurements_["third_fftw"] = stop_total - start_third_fft;
    measurements_["third_permute"] = 0.0;
    ////////////////////////////////////////////////////////////////
    return std::move(values_vec_);
}

void hpxfft::fft3D::shared::sync::write_plans_to_file(std::string file_path)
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

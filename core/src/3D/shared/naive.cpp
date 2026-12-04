#include "../../../include/hpxfft/3D/shared/naive.hpp"

#include "../../../include/hpxfft/util/transform_guard.hpp"

void hpxfft::fft3D::shared::naive::initialize(vector_3d values_vec, const std::string PLAN_FLAG, const std::size_t nz)
{
    initialize_strided(std::move(values_vec), PLAN_FLAG, nz, "the 3D shared naive");
    // resize futures
    fft_z_r2c_futures_.resize(dim_c_x_);
    fft_y_c2c_futures_.resize(dim_c_x_);
    fft_x_c2c_futures_.resize(dim_c_y_);
}

// one task per x-slice: the r2c transforms of all its rows
void hpxfft::fft3D::shared::naive::fft_1d_r2c_row_wrapper(naive *th, const std::size_t i)
{
    for (std::size_t j = 0; j < th->dim_c_y_; ++j)
    {
        th->fft_1d_r2c_inplace(i, j);
    }
}

void hpxfft::fft3D::shared::naive::fft_c2c_y_slice_wrapper(naive *th, const std::size_t i)
{
    th->fft_c2c_y_slice_inplace(i);
}

void hpxfft::fft3D::shared::naive::fft_c2c_x_slice_wrapper(naive *th, const std::size_t j)
{
    th->fft_c2c_x_slice_inplace(j);
}

// 3D FFT algorithm: r2c transforms of the z-rows, then c2c transforms along y and along x, all in place. There are no
// permutations: the y and x transforms read and write strided data through FFTW's buffered plans (see c2c_many).
hpxfft::fft3D::shared::vector_3d hpxfft::fft3D::shared::naive::fft_3d_r2c()
{
    hpxfft::util::begin_transform(ready_, "fft_3d_r2c of the 3D shared naive");
    auto start_total = t_.now();

    /////////////////////////////////////////////////////////////////
    // First dimension (Z)
    for (std::size_t i = 0; i < dim_c_x_; ++i)
    {
        fft_z_r2c_futures_[i] = hpx::async(&fft_1d_r2c_row_wrapper, this, i);
    }
    hpx::shared_future<vector_future> all_fft_z_r2c_futures = hpx::when_all(fft_z_r2c_futures_);

    /////////////////////////////////////////////////////////////////
    // Second dimension (Y)
    for (std::size_t i = 0; i < dim_c_x_; ++i)
    {
        fft_y_c2c_futures_[i] = all_fft_z_r2c_futures.then(
            hpx::launch::sync,
            [=, this](hpx::shared_future<vector_future> r)
            {
                r.get();
                return hpx::async(&fft_c2c_y_slice_wrapper, this, i);
            });
    }
    hpx::shared_future<vector_future> all_fft_y_c2c_futures = hpx::when_all(fft_y_c2c_futures_);

    /////////////////////////////////////////////////////////////////
    // Third dimension (X)
    for (std::size_t j = 0; j < dim_c_y_; ++j)
    {
        fft_x_c2c_futures_[j] = all_fft_y_c2c_futures.then(
            hpx::launch::sync,
            [=, this](hpx::shared_future<vector_future> r)
            {
                r.get();
                return hpx::async(&fft_c2c_x_slice_wrapper, this, j);
            });
    }
    hpx::wait_all(fft_x_c2c_futures_);

    auto stop_total = t_.now();
    ////////////////////////////////////////////////////////////////
    // additional runtimes
    measurements_["total"] = stop_total - start_total;

    return std::move(values_vec_);
}

void hpxfft::fft3D::shared::naive::write_plans_to_file(std::string file_path)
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

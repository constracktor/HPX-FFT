#include "../../../include/hpxfft/3D/shared/loop.hpp"

#include "../../../include/hpxfft/util/real_length.hpp"
#include "../../../include/hpxfft/util/transform_guard.hpp"
#include <limits>
#include <stdexcept>

void hpxfft::fft3D::shared::loop::initialize(vector_3d values_vec, const std::string PLAN_FLAG, const std::size_t nz)
{
    // a failed initialize leaves the object without a transform to run
    ready_ = false;
    values_vec_ = std::move(values_vec);
    if (values_vec_.n_z() % 2 != 0)
    {
        // the strided plans address the rows in whole complex values
        throw std::invalid_argument("the row length (n_z) of the 3D shared loop must be even");
    }
    dim_c_x_ = values_vec_.n_x();
    dim_c_y_ = values_vec_.n_y();
    dim_c_z_ = values_vec_.n_z() / 2;
    dim_r_z_ = hpxfft::util::real_length(dim_c_z_, nz, "nz");
    // FFTW doubles the strides internally (complex values are pairs of doubles), so they must stay below INT_MAX / 2
    constexpr std::size_t max_stride = std::numeric_limits<int>::max() / 2;
    if (dim_c_x_ > max_stride || dim_c_y_ > max_stride || dim_c_y_ * dim_c_z_ > max_stride)
    {
        throw std::invalid_argument("the 3D shared loop supports strides up to INT_MAX / 2");
    }
    // FFTW planning with measure or higher overwrites the arrays it plans with, so the plans are made on a scratch
    // array of the same shape (the plans can be executed on any array with this layout and alignment)
    vector_3d scratch(dim_c_x_, dim_c_y_, 2 * dim_c_z_, vector_3d::uninitialized);
    auto *scratch_c = reinterpret_cast<fftw_complex *>(scratch.vector_z(0, 0));
    auto start_plan = t_.now();
    // r2c in z-direction of the contiguous rows
    fftw_r2c_adapter_dir_z_ = hpxfft::util::fftw_adapter::r2c_1d();
    fftw_r2c_adapter_dir_z_.plan(dim_r_z_, PLAN_FLAG, scratch.vector_z(0, 0), scratch_c);
    // c2c in y-direction of one x-slice, in place: all z columns at once, stride one row of the slice
    fft_c2c_y_slice_ = hpxfft::util::fftw_adapter::c2c_many();
    fft_c2c_y_slice_.plan(
        static_cast<int>(dim_c_y_),
        static_cast<int>(dim_c_z_),
        static_cast<int>(dim_c_z_),
        1,
        PLAN_FLAG,
        scratch_c,
        scratch_c,
        hpxfft::util::fftw_adapter::direction::forward);
    // c2c in x-direction of one y-slice, in place: all z columns at once, stride one x-slice
    fft_c2c_x_slice_ = hpxfft::util::fftw_adapter::c2c_many();
    fft_c2c_x_slice_.plan(
        static_cast<int>(dim_c_x_),
        static_cast<int>(dim_c_z_),
        static_cast<int>(dim_c_y_ * dim_c_z_),
        1,
        PLAN_FLAG,
        scratch_c,
        scratch_c,
        hpxfft::util::fftw_adapter::direction::forward);
    auto stop_plan = t_.now();
    measurements_["plan"] = stop_plan - start_plan;
    // compute overall plan flops
    double add_z, mul_z, fma_z;
    fftw_r2c_adapter_dir_z_.flops(&add_z, &mul_z, &fma_z);
    double add_y, mul_y, fma_y;
    fft_c2c_y_slice_.flops(&add_y, &mul_y, &fma_y);
    double add_x, mul_x, fma_x;
    fft_c2c_x_slice_.flops(&add_x, &mul_x, &fma_x);
    measurements_["plan_flops"] = dim_c_x_ * dim_c_y_ * (add_z + mul_z + fma_z) + dim_c_x_ * (add_y + mul_y + fma_y)
                                  + dim_c_y_ * (add_x + mul_x + fma_x);
    // allow one transform
    ready_ = true;
}

// c2c in y-direction of the x-slice i, in place
void hpxfft::fft3D::shared::loop::fft_c2c_y_slice_inplace(const std::size_t i)
{
    auto *data = reinterpret_cast<fftw_complex *>(values_vec_.vector_z(i, 0));
    fft_c2c_y_slice_.execute(data, data);
}

// c2c in x-direction of the y-slice j, in place
void hpxfft::fft3D::shared::loop::fft_c2c_x_slice_inplace(const std::size_t j)
{
    auto *data = reinterpret_cast<fftw_complex *>(values_vec_.vector_z(0, j));
    fft_c2c_x_slice_.execute(data, data);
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
    // Write first plan
    fprintf(file_name, "FFTW r2c 1D plan:\n");
    fftw_r2c_adapter_dir_z_.print_plan(file_name);
    fprintf(file_name, "\n");
    // Write second plan
    fprintf(file_name, "FFTW c2c strided plan direction y (one x-slice):\n");
    fft_c2c_y_slice_.print_plan(file_name);
    fprintf(file_name, "\n");
    // Write third plan
    fprintf(file_name, "FFTW c2c strided plan direction x (one y-slice):\n");
    fft_c2c_x_slice_.print_plan(file_name);
    fprintf(file_name, "\n\n");
    // Close file
    fclose(file_name);
}

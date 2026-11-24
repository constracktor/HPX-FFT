#include "../../../include/hpxfft/2D/shared/loop.hpp"

#include "../../../include/hpxfft/util/real_length.hpp"
#include "../../../include/hpxfft/util/transform_guard.hpp"
#include <algorithm>
#include <hpx/parallel/algorithms/for_loop.hpp>
#include <limits>
#include <stdexcept>

namespace
{
// Number of adjacent columns that one task transforms with a single strided plan. FFTW gathers them into a small
// buffer, transforms them and scatters them back: a run of this many complex values per row is read at a time.
constexpr std::size_t column_block = 32;
}  // namespace

// FFT backend
void hpxfft::fft2D::shared::loop::fft_1d_r2c_inplace(const std::size_t i)
{
    fft_r2c_adapter_.execute(values_vec_.row(i), reinterpret_cast<fftw_complex *>(values_vec_.row(i)));
}

// c2c in x-direction of the columns [block * column_block, (block + 1) * column_block), in place on the rows
void hpxfft::fft2D::shared::loop::fft_c2c_columns_inplace(const std::size_t block)
{
    const std::size_t first = block * column_block;
    auto *data = reinterpret_cast<fftw_complex *>(values_vec_.row(0)) + first;
    // the last block holds the remaining columns, unless all columns fit into one block
    const bool full_block = first + column_block <= dim_c_y_ || dim_c_y_ <= column_block;
    auto &adapter = full_block ? fft_c2c_columns_ : fft_c2c_tail_;
    adapter.execute(data, data);
}

// 2D FFT algorithm: r2c transforms of the rows, then c2c transforms of the columns, both in place. There is no
// transpose: the column transforms read and write strided data through FFTW's buffered plans (see c2c_many).
hpxfft::fft2D::shared::vector_2d hpxfft::fft2D::shared::loop::fft_2d_r2c_par()
{
    hpxfft::util::begin_transform(ready_, "fft_2d_r2c_par of the 2D shared loop");
    const std::size_t n_blocks = (dim_c_y_ + column_block - 1) / column_block;
    /////////////////////////////////////////////////////////////////
    // first dimension
    auto start_total = t_.now();
    hpx::experimental::for_loop(
        hpx::execution::par,
        0,
        dim_c_x_,
        [&](auto i)
        {
            // 1d FFT r2c in y-direction
            fft_1d_r2c_inplace(i);
        });
    // second dimension
    auto start_second_fft = t_.now();
    hpx::experimental::for_loop(
        hpx::execution::par,
        0,
        n_blocks,
        [&](auto i)
        {
            // 1D FFT c2c in x-direction
            fft_c2c_columns_inplace(i);
        });
    auto stop_total = t_.now();
    ////////////////////////////////////////////////////////////////
    // additional runtimes (the transposes of the other variants do not exist here)
    measurements_["total"] = stop_total - start_total;
    measurements_["first_fftw"] = start_second_fft - start_total;
    measurements_["first_trans"] = 0.0;
    measurements_["second_fftw"] = stop_total - start_second_fft;
    measurements_["second_trans"] = 0.0;

    return std::move(values_vec_);
}

hpxfft::fft2D::shared::vector_2d hpxfft::fft2D::shared::loop::fft_2d_r2c_seq()
{
    hpxfft::util::begin_transform(ready_, "fft_2d_r2c_seq of the 2D shared loop");
    const std::size_t n_blocks = (dim_c_y_ + column_block - 1) / column_block;
    /////////////////////////////////////////////////////////////////
    // first dimension
    auto start_total = t_.now();
    for (std::size_t i = 0; i < dim_c_x_; ++i)
    {
        // 1d FFT r2c in y-direction
        fft_1d_r2c_inplace(i);
    }
    // second dimension
    auto start_second_fft = t_.now();
    for (std::size_t i = 0; i < n_blocks; ++i)
    {
        // 1d FFT c2c in x-direction
        fft_c2c_columns_inplace(i);
    }
    ////////////////////////////////////////////////////////////////
    // additional runtimes
    auto stop_total = t_.now();
    measurements_["total"] = stop_total - start_total;
    measurements_["first_fftw"] = start_second_fft - start_total;
    measurements_["first_trans"] = 0.0;
    measurements_["second_fftw"] = stop_total - start_second_fft;
    measurements_["second_trans"] = 0.0;

    return std::move(values_vec_);
}

// initialization
void hpxfft::fft2D::shared::loop::initialize(vector_2d values_vec, const std::string PLAN_FLAG, const std::size_t ny)
{
    // a failed initialize leaves the object without a transform to run
    ready_ = false;
    // move data into own data structure
    values_vec_ = std::move(values_vec);
    // parameters
    if (values_vec_.n_col() % 2 != 0)
    {
        // the strided plans address the rows in whole complex values
        throw std::invalid_argument("the row length (n_col) of the 2D shared loop must be even");
    }
    dim_c_x_ = values_vec_.n_row();
    dim_c_y_ = values_vec_.n_col() / 2;
    dim_r_y_ = hpxfft::util::real_length(dim_c_y_, ny, "ny");
    // FFTW doubles the strides internally (complex values are pairs of doubles), so they must stay below INT_MAX / 2
    constexpr std::size_t max_stride = std::numeric_limits<int>::max() / 2;
    if (dim_c_x_ > max_stride || dim_c_y_ > max_stride)
    {
        throw std::invalid_argument("the 2D shared loop supports dimensions up to INT_MAX / 2");
    }
    // FFTW planning with measure or higher overwrites the arrays it plans with, so the plans are made on a scratch
    // array of the same shape (the plans can be executed on any array with this layout and alignment)
    vector_2d scratch(dim_c_x_, 2 * dim_c_y_, vector_2d::uninitialized);
    auto *scratch_c = reinterpret_cast<fftw_complex *>(scratch.row(0));
    // create FFTW plans
    auto start_plan = t_.now();
    // r2c in y-direction
    fft_r2c_adapter_ = hpxfft::util::fftw_adapter::r2c_1d();
    fft_r2c_adapter_.plan(dim_r_y_, PLAN_FLAG, scratch.row(0), scratch_c);
    // c2c in x-direction: column_block columns at a time, and the remaining columns
    const std::size_t block = std::min(column_block, dim_c_y_);
    const std::size_t tail = dim_c_y_ % column_block;
    fft_c2c_columns_ = hpxfft::util::fftw_adapter::c2c_many();
    fft_c2c_columns_.plan(
        static_cast<int>(dim_c_x_),
        static_cast<int>(block),
        static_cast<int>(dim_c_y_),
        1,
        PLAN_FLAG,
        scratch_c,
        scratch_c,
        hpxfft::util::fftw_adapter::direction::forward);
    fft_c2c_tail_ = hpxfft::util::fftw_adapter::c2c_many();
    if (tail > 0 && dim_c_y_ > column_block)
    {
        fft_c2c_tail_.plan(
            static_cast<int>(dim_c_x_),
            static_cast<int>(tail),
            static_cast<int>(dim_c_y_),
            1,
            PLAN_FLAG,
            scratch_c,
            scratch_c,
            hpxfft::util::fftw_adapter::direction::forward);
    }
    auto stop_plan = t_.now();
    measurements_["plan"] = stop_plan - start_plan;
    // compute overall plan flops
    double add_r2c, mul_r2c, fma_r2c;
    fft_r2c_adapter_.flops(&add_r2c, &mul_r2c, &fma_r2c);
    double add_c2c, mul_c2c, fma_c2c;
    fft_c2c_columns_.flops(&add_c2c, &mul_c2c, &fma_c2c);
    double flops_columns = (dim_c_y_ / column_block) * (add_c2c + mul_c2c + fma_c2c);
    if (dim_c_y_ <= column_block)
    {
        flops_columns = add_c2c + mul_c2c + fma_c2c;
    }
    else if (tail > 0)
    {
        double add_tail, mul_tail, fma_tail;
        fft_c2c_tail_.flops(&add_tail, &mul_tail, &fma_tail);
        flops_columns += add_tail + mul_tail + fma_tail;
    }
    measurements_["plan_flops"] = dim_c_x_ * (add_r2c + mul_r2c + fma_r2c) + flops_columns;
    // allow one transform
    ready_ = true;
}

// helpers
hpxfft::real hpxfft::fft2D::shared::loop::get_measurement(const std::string &name) const
{
    return hpxfft::util::get_measurement(measurements_, name);
}

void hpxfft::fft2D::shared::loop::write_plans_to_file(std::string file_path)
{
    // Open file
    FILE *file_name = fopen(file_path.c_str(), "a");
    if (!file_name)
    {
        throw std::runtime_error("Failed to open file: " + file_path);
    }
    // Write first plan
    fprintf(file_name, "FFTW r2c 1D plan:\n");
    fft_r2c_adapter_.print_plan(file_name);
    fprintf(file_name, "\n");
    // Write second plan
    fprintf(file_name, "FFTW c2c strided plan of the columns (%zu rows):\n", dim_c_x_);
    fft_c2c_columns_.print_plan(file_name);
    fprintf(file_name, "\n");
    if (dim_c_y_ > column_block && dim_c_y_ % column_block > 0)
    {
        fprintf(file_name, "FFTW c2c strided plan of the last %zu columns:\n", dim_c_y_ % column_block);
        fft_c2c_tail_.print_plan(file_name);
        fprintf(file_name, "\n");
    }
    fprintf(file_name, "\n");
    // Close file
    fclose(file_name);
}

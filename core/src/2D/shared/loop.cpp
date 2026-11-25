#include "../../../include/hpxfft/2D/shared/loop.hpp"

#include "../../../include/hpxfft/util/real_length.hpp"
#include "../../../include/hpxfft/util/transform_guard.hpp"
#include "../../../include/hpxfft/util/transpose.hpp"
#include <algorithm>
#include <hpx/parallel/algorithms/for_loop.hpp>
#include <limits>
#include <stdexcept>

namespace
{
// Number of adjacent columns that one task transforms with a single strided plan. FFTW gathers them into a small
// buffer, transforms them and scatters them back: a run of this many complex values per row is read at a time.
constexpr std::size_t column_block = 32;

// A column of more than this many bytes does not fit into the L2 cache of the target machines (512 KiB): the strided
// column transforms then read from memory at a stride of one row per value and fall behind the tiled transposes.
constexpr std::size_t column_cache_bytes = 512 * 1024;

std::size_t tile_count(const std::size_t n)
{
    return (n + hpxfft::util::transpose_tile - 1) / hpxfft::util::transpose_tile;
}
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

void hpxfft::fft2D::shared::loop::fft_1d_c2c_inplace(const std::size_t i)
{
    fft_c2c_adapter_.execute(reinterpret_cast<fftw_complex *>(trans_values_vec_.row(i)),
                             reinterpret_cast<fftw_complex *>(trans_values_vec_.row(i)));
}

// Transposes the columns [tile * transpose_tile, (tile + 1) * transpose_tile) of the source matrix (see
// transpose_complex), y-direction to x-direction: trans(y, x) = values(x, y)
void hpxfft::fft2D::shared::loop::transpose_shared_y_to_x(const std::size_t tile)
{
    const std::size_t first = tile * hpxfft::util::transpose_tile;
    const std::size_t count = std::min(hpxfft::util::transpose_tile, dim_c_y_ - first);
    hpxfft::util::transpose_complex(
        values_vec_.row(0) + 2 * first,
        values_vec_.n_col(),
        trans_values_vec_.row(first),
        trans_values_vec_.n_col(),
        dim_c_x_,
        count);
}

// x-direction to y-direction: values(x, y) = trans(y, x)
void hpxfft::fft2D::shared::loop::transpose_shared_x_to_y(const std::size_t tile)
{
    const std::size_t first = tile * hpxfft::util::transpose_tile;
    const std::size_t count = std::min(hpxfft::util::transpose_tile, dim_c_x_ - first);
    hpxfft::util::transpose_complex(
        trans_values_vec_.row(0) + 2 * first,
        trans_values_vec_.n_col(),
        values_vec_.row(first),
        values_vec_.n_col(),
        dim_c_y_,
        count);
}

// Runs body(i) for i in [0, count), in parallel or sequentially
template <typename F>
static void for_each_index(const bool parallel, const std::size_t count, F &&body)
{
    if (parallel)
    {
        hpx::experimental::for_loop(hpx::execution::par, std::size_t(0), count, body);
    }
    else
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            body(i);
        }
    }
}

// 2D FFT algorithm: r2c transforms of the rows, then c2c transforms of the columns. The columns are either transformed
// in place through FFTW's buffered strided plans (see c2c_many), without a transpose, or, for columns that exceed the
// L2 cache, transposed in tiles, transformed as contiguous rows and transposed back.
hpxfft::fft2D::shared::vector_2d hpxfft::fft2D::shared::loop::fft_2d_r2c(const bool parallel)
{
    /////////////////////////////////////////////////////////////////
    // first dimension
    auto start_total = t_.now();
    for_each_index(parallel, dim_c_x_, [&](auto i) { fft_1d_r2c_inplace(i); });
    // second dimension
    double start_first_trans = 0.0, start_second_fft = 0.0, start_second_trans = 0.0;
    if (tiled_)
    {
        start_first_trans = t_.now();
        for_each_index(parallel, tile_count(dim_c_y_), [&](auto i) { transpose_shared_y_to_x(i); });
        start_second_fft = t_.now();
        for_each_index(parallel, dim_c_y_, [&](auto i) { fft_1d_c2c_inplace(i); });
        start_second_trans = t_.now();
        for_each_index(parallel, tile_count(dim_c_x_), [&](auto i) { transpose_shared_x_to_y(i); });
    }
    else
    {
        start_first_trans = start_second_fft = t_.now();
        const std::size_t n_blocks = (dim_c_y_ + column_block - 1) / column_block;
        for_each_index(parallel, n_blocks, [&](auto i) { fft_c2c_columns_inplace(i); });
    }
    auto stop_total = t_.now();
    if (!tiled_)
    {
        // no second transpose: its time is exactly zero
        start_second_trans = stop_total;
    }
    ////////////////////////////////////////////////////////////////
    // additional runtimes (the transposes only exist for the tiled strategy)
    measurements_["total"] = stop_total - start_total;
    measurements_["first_fftw"] = start_first_trans - start_total;
    measurements_["first_trans"] = start_second_fft - start_first_trans;
    measurements_["second_fftw"] = start_second_trans - start_second_fft;
    measurements_["second_trans"] = stop_total - start_second_trans;

    return std::move(values_vec_);
}

hpxfft::fft2D::shared::vector_2d hpxfft::fft2D::shared::loop::fft_2d_r2c_par()
{
    hpxfft::util::begin_transform(ready_, "fft_2d_r2c_par of the 2D shared loop");
    return fft_2d_r2c(true);
}

hpxfft::fft2D::shared::vector_2d hpxfft::fft2D::shared::loop::fft_2d_r2c_seq()
{
    hpxfft::util::begin_transform(ready_, "fft_2d_r2c_seq of the 2D shared loop");
    return fft_2d_r2c(false);
}

// initialization
void hpxfft::fft2D::shared::loop::initialize(
    vector_2d values_vec, const std::string PLAN_FLAG, const std::size_t ny, const column_strategy strategy)
{
    // a failed initialize leaves the object without a transform to run
    ready_ = false;
    // move data into own data structure
    values_vec_ = std::move(values_vec);
    trans_values_vec_ = vector_2d();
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
    tiled_ = strategy == column_strategy::tiled
             || (strategy == column_strategy::automatic && dim_c_x_ * sizeof(fftw_complex) > column_cache_bytes);
    // FFTW planning with measure or higher overwrites the arrays it plans with, so the plans are made on scratch
    // arrays (the plans can be executed on any array with the same layout and alignment). The strided plans need the
    // layout of the whole matrix; the plans of single rows only one row.
    vector_2d scratch;
    if (tiled_)
    {
        // c2c in x-direction runs on the transposed matrix, which has dim_c_y_ rows of dim_c_x_ complex values
        trans_values_vec_ = vector_2d(dim_c_y_, 2 * dim_c_x_, vector_2d::uninitialized);
        scratch = vector_2d(1, 2 * dim_c_y_, vector_2d::uninitialized);
    }
    else
    {
        scratch = vector_2d(dim_c_x_, 2 * dim_c_y_, vector_2d::uninitialized);
    }
    auto *scratch_c = reinterpret_cast<fftw_complex *>(scratch.row(0));
    // create FFTW plans
    auto start_plan = t_.now();
    // r2c in y-direction
    fft_r2c_adapter_ = hpxfft::util::fftw_adapter::r2c_1d();
    fft_r2c_adapter_.plan(dim_r_y_, PLAN_FLAG, scratch.row(0), scratch_c);
    fft_c2c_columns_ = hpxfft::util::fftw_adapter::c2c_many();
    fft_c2c_tail_ = hpxfft::util::fftw_adapter::c2c_many();
    fft_c2c_adapter_ = hpxfft::util::fftw_adapter::c2c_1d();
    if (tiled_)
    {
        auto *trans_c = reinterpret_cast<fftw_complex *>(trans_values_vec_.row(0));
        fft_c2c_adapter_.plan(
            static_cast<int>(dim_c_x_), PLAN_FLAG, trans_c, trans_c, hpxfft::util::fftw_adapter::direction::forward);
    }
    else
    {
        // c2c in x-direction: column_block columns at a time, and the remaining columns
        const std::size_t block = std::min(column_block, dim_c_y_);
        const std::size_t tail = dim_c_y_ % column_block;
        fft_c2c_columns_.plan(
            static_cast<int>(dim_c_x_),
            static_cast<int>(block),
            static_cast<int>(dim_c_y_),
            1,
            PLAN_FLAG,
            scratch_c,
            scratch_c,
            hpxfft::util::fftw_adapter::direction::forward);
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
    }
    auto stop_plan = t_.now();
    measurements_["plan"] = stop_plan - start_plan;
    // compute overall plan flops
    double add_r2c, mul_r2c, fma_r2c;
    fft_r2c_adapter_.flops(&add_r2c, &mul_r2c, &fma_r2c);
    double flops_columns;
    if (tiled_)
    {
        double add_c2c, mul_c2c, fma_c2c;
        fft_c2c_adapter_.flops(&add_c2c, &mul_c2c, &fma_c2c);
        flops_columns = dim_c_y_ * (add_c2c + mul_c2c + fma_c2c);
    }
    else
    {
        double add_c2c, mul_c2c, fma_c2c;
        fft_c2c_columns_.flops(&add_c2c, &mul_c2c, &fma_c2c);
        const std::size_t tail = dim_c_y_ % column_block;
        flops_columns = (dim_c_y_ / column_block) * (add_c2c + mul_c2c + fma_c2c);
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
    if (tiled_)
    {
        fprintf(file_name, "FFTW c2c 1D plan of the transposed columns:\n");
        fft_c2c_adapter_.print_plan(file_name);
        fprintf(file_name, "\n\n");
        fclose(file_name);
        return;
    }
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

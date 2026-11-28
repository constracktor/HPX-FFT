#include "../../../include/hpxfft/2D/shared/sync.hpp"

#include "../../../include/hpxfft/util/real_length.hpp"
#include "../../../include/hpxfft/util/transform_guard.hpp"
#include "../../../include/hpxfft/util/transpose.hpp"
#include <algorithm>

// FFT backend
void hpxfft::fft2D::shared::sync::fft_1d_r2c_inplace(const std::size_t i)
{
    fft_r2c_adapter_.execute(values_vec_.row(i), reinterpret_cast<fftw_complex *>(values_vec_.row(i)));
}

void hpxfft::fft2D::shared::sync::fft_1d_c2c_inplace(const std::size_t i)
{
    fft_c2c_adapter_.execute(reinterpret_cast<fftw_complex *>(trans_values_vec_.row(i)),
                             reinterpret_cast<fftw_complex *>(trans_values_vec_.row(i)));
}

// Transposes the tile of {transpose_tile} rows [tile * transpose_tile, ...) of the transposed matrix: y-direction to
// x-direction, trans(y, x) = values(x, y), see transpose_complex
void hpxfft::fft2D::shared::sync::transpose_shared_y_to_x(const std::size_t tile)
{
    const std::size_t first = tile * hpxfft::util::transpose_tile;
    const std::size_t count = std::min(hpxfft::util::transpose_tile, dim_c_y_ - first);
    hpxfft::util::transpose_complex(values_vec_.row(0) + 2 * first,
                                    values_vec_.n_col(),
                                    trans_values_vec_.row(first),
                                    trans_values_vec_.n_col(),
                                    dim_c_x_,
                                    count);
}

// x-direction to y-direction for the same tile of rows of the transposed matrix: values(x, y) = trans(y, x)
void hpxfft::fft2D::shared::sync::transpose_shared_x_to_y(const std::size_t tile)
{
    const std::size_t first = tile * hpxfft::util::transpose_tile;
    const std::size_t count = std::min(hpxfft::util::transpose_tile, dim_c_y_ - first);
    hpxfft::util::transpose_complex(trans_values_vec_.row(first),
                                    trans_values_vec_.n_col(),
                                    values_vec_.row(0) + 2 * first,
                                    values_vec_.n_col(),
                                    count,
                                    dim_c_x_);
}

// wrappers
void hpxfft::fft2D::shared::sync::fft_1d_r2c_inplace_wrapper(sync *th, const std::size_t i)
{
    th->fft_1d_r2c_inplace(i);
}

void hpxfft::fft2D::shared::sync::fft_1d_c2c_inplace_wrapper(sync *th, const std::size_t i)
{
    th->fft_1d_c2c_inplace(i);
}

void hpxfft::fft2D::shared::sync::transpose_shared_y_to_x_wrapper(sync *th, const std::size_t index)
{
    th->transpose_shared_y_to_x(index);
}

void hpxfft::fft2D::shared::sync::transpose_shared_x_to_y_wrapper(sync *th, const std::size_t index_trans)
{
    th->transpose_shared_x_to_y(index_trans);
}

// c2c in x-direction of the columns of block `block`, in place on the rows
void hpxfft::fft2D::shared::sync::fft_c2c_columns_inplace(const std::size_t block)
{
    fft_c2c_columns_.execute(reinterpret_cast<fftw_complex *>(values_vec_.row(0)), block);
}

// 2D FFT algorithm: the columns are transformed in place through strided plans, or, for columns that exceed the L2
// cache, through the transposes of this variant
hpxfft::fft2D::shared::vector_2d hpxfft::fft2D::shared::sync::fft_2d_r2c()
{
    hpxfft::util::begin_transform(ready_, "fft_2d_r2c of the 2D shared sync");
    return transposing_ ? fft_2d_r2c_transposing() : fft_2d_r2c_strided();
}

hpxfft::fft2D::shared::vector_2d hpxfft::fft2D::shared::sync::fft_2d_r2c_strided()
{
    auto start_total = t_.now();
    // first dimension
    for (std::size_t i = 0; i < dim_c_x_; ++i)
    {
        // 1d FFT r2c in y-direction
        r2c_futures_[i] = hpx::async(&fft_1d_r2c_inplace_wrapper, this, i);
    }
    // global synchronization step
    hpx::wait_all(r2c_futures_);
    // second dimension
    auto start_second_fft = t_.now();
    for (std::size_t block = 0; block < c2c_futures_.size(); ++block)
    {
        // 1D FFT in x-direction of a block of columns, in place
        c2c_futures_[block] = hpx::async([this, block] { fft_c2c_columns_inplace(block); });
    }
    // global synchronization step
    hpx::wait_all(c2c_futures_);
    auto stop_total = t_.now();
    ////////////////////////////////////////////////////////////////
    // additional runtimes (the strided columns need no transposes)
    measurements_["total"] = stop_total - start_total;
    measurements_["first_fftw"] = start_second_fft - start_total;
    measurements_["first_trans"] = 0.0;
    measurements_["second_fftw"] = stop_total - start_second_fft;
    measurements_["second_trans"] = 0.0;

    return std::move(values_vec_);
}

// 2D FFT algorithm with transposes
hpxfft::fft2D::shared::vector_2d hpxfft::fft2D::shared::sync::fft_2d_r2c_transposing()
{
    auto start_total = t_.now();
    // first dimension
    for (std::size_t i = 0; i < dim_c_x_; ++i)
    {
        // 1d FFT r2c in y-direction
        r2c_futures_[i] = hpx::async(&fft_1d_r2c_inplace_wrapper, this, i);
    }
    // global synchronization step
    hpx::wait_all(r2c_futures_);
    auto start_first_trans = t_.now();
    for (std::size_t i = 0; i < hpxfft::util::transpose_tiles(dim_c_y_); ++i)
    {
        // transpose of a tile of rows from y-direction to x-direction
        trans_y_to_x_futures_[i] = hpx::async(&hpxfft::fft2D::shared::sync::transpose_shared_y_to_x_wrapper, this, i);
    }
    // global synchronization step
    hpx::wait_all(trans_y_to_x_futures_);
    // second dimension
    auto start_second_fft = t_.now();
    for (std::size_t i = 0; i < dim_c_y_; ++i)
    {
        // 1D FFT in x-direction
        c2c_futures_[i] = hpx::async(&hpxfft::fft2D::shared::sync::fft_1d_c2c_inplace_wrapper, this, i);
    }
    // global synchronization step
    hpx::wait_all(c2c_futures_);
    auto start_second_trans = t_.now();
    for (std::size_t i = 0; i < hpxfft::util::transpose_tiles(dim_c_y_); ++i)
    {
        trans_x_to_y_futures_[i] = hpx::async(&hpxfft::fft2D::shared::sync::transpose_shared_x_to_y_wrapper, this, i);
    }
    // global synchronization step
    hpx::wait_all(trans_x_to_y_futures_);
    auto stop_total = t_.now();
    ////////////////////////////////////////////////////////////////
    // additional runtimes
    measurements_["total"] = stop_total - start_total;
    measurements_["first_fftw"] = start_first_trans - start_total;
    measurements_["first_trans"] = start_second_fft - start_first_trans;
    measurements_["second_fftw"] = start_second_trans - start_second_fft;
    measurements_["second_trans"] = stop_total - start_second_trans;

    return std::move(values_vec_);
}

// initialization
void hpxfft::fft2D::shared::sync::initialize(hpxfft::fft2D::shared::vector_2d values_vec,
                                             const std::string PLAN_FLAG,
                                             const std::size_t ny,
                                             const column_strategy strategy)
{
    // a failed initialize leaves the object without a transform to run
    ready_ = false;
    // move data into own data structure
    values_vec_ = std::move(values_vec);
    // parameters
    hpxfft::util::check_strided_shape_2d(values_vec_.n_row(), values_vec_.n_col(), "the 2D shared sync");
    dim_c_x_ = values_vec_.n_row();
    dim_c_y_ = values_vec_.n_col() / 2;
    dim_r_y_ = hpxfft::util::real_length(dim_c_y_, ny, "ny");
    transposing_ = hpxfft::util::use_transposes(strategy, dim_c_x_);
    fft_c2c_columns_ = hpxfft::util::strided_columns();
    if (transposing_)
    {
        // resize transposed data structure
        trans_values_vec_ = std::move(vector_2d(dim_c_y_, 2 * dim_c_x_, vector_2d::uninitialized));
        // create FFTW plans
        // r2c in y-direction
        fft_r2c_adapter_ = hpxfft::util::fftw_adapter::r2c_1d();
        // (planning with measure overwrites the array: one row of the input shape as scratch)
        vector_2d r2c_scratch(1, 2 * dim_c_y_, vector_2d::uninitialized);
        fft_r2c_adapter_.plan(
            dim_r_y_, PLAN_FLAG, r2c_scratch.row(0), reinterpret_cast<fftw_complex *>(r2c_scratch.row(0)));
        // c2c in x-direction
        fft_c2c_adapter_ = hpxfft::util::fftw_adapter::c2c_1d();
        fft_c2c_adapter_.plan(dim_c_x_,
                              PLAN_FLAG,
                              reinterpret_cast<fftw_complex *>(trans_values_vec_.row(0)),
                              reinterpret_cast<fftw_complex *>(trans_values_vec_.row(0)),
                              hpxfft::util::fftw_adapter::direction::forward);
    }
    else
    {
        // FFTW planning with measure or higher overwrites the arrays it plans with, so the plans are made on a
        // scratch array of the same shape (the plans can be executed on any array with this layout and alignment)
        trans_values_vec_ = vector_2d();
        vector_2d scratch(dim_c_x_, 2 * dim_c_y_, vector_2d::uninitialized);
        auto *scratch_c = reinterpret_cast<fftw_complex *>(scratch.row(0));
        fft_r2c_adapter_ = hpxfft::util::fftw_adapter::r2c_1d();
        fft_r2c_adapter_.plan(dim_r_y_, PLAN_FLAG, scratch.row(0), scratch_c);
        fft_c2c_columns_.plan(dim_c_x_, dim_c_y_, PLAN_FLAG, scratch_c);
    }
    // resize futures
    r2c_futures_.resize(dim_c_x_);
    if (transposing_)
    {
        trans_y_to_x_futures_.resize(hpxfft::util::transpose_tiles(dim_c_y_));
        c2c_futures_.resize(dim_c_y_);
        trans_x_to_y_futures_.resize(hpxfft::util::transpose_tiles(dim_c_y_));
    }
    else
    {
        c2c_futures_.resize(fft_c2c_columns_.blocks());
    }
    // allow one transform
    ready_ = true;
}

// helpers
hpxfft::real hpxfft::fft2D::shared::sync::get_measurement(const std::string &name) const
{
    return hpxfft::util::get_measurement(measurements_, name);
}

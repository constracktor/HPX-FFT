#pragma once
#ifndef hpxfft_shared_naive_H_INCLUDED
#define hpxfft_shared_naive_H_INCLUDED

#include "../../util/adapter_fftw.hpp"
#include "../../util/measurement.hpp"  // for hpxfft::util::get_measurement
#include "../../util/real.hpp"
#include "../../util/strided_columns.hpp"
#include "../../util/vector_2d.hpp"  // for hpxfft::util::vector_2d
#include <hpx/future.hpp>
#include <hpx/timing/high_resolution_timer.hpp>  // for hpx::chrono::high_resolution_timer

namespace hpxfft::fft2D::shared
{
using vector_2d = hpxfft::util::vector_2d<real>;

struct naive
{
    typedef std::vector<hpx::future<void>> vector_future;

  public:
    naive() = default;

    // see hpxfft::util::column_strategy: strided plans in place, or the transposes of this variant (tiled)
    using column_strategy = hpxfft::util::column_strategy;

    // ny: number of real values per row; 0 derives it from the row length as 2 * (n_col / 2 - 1)
    void initialize(vector_2d values_vec,
                    const std::string PLAN_FLAG,
                    const std::size_t ny = 0,
                    const column_strategy strategy = column_strategy::automatic);

    // One transform per initialize: the result is moved out of the object, so calling the transform again without a
    // new initialize throws std::logic_error.
    vector_2d fft_2d_r2c();

    real get_measurement(const std::string &name) const;

  private:
    // the two ways to transform the columns
    vector_2d fft_2d_r2c_strided();
    vector_2d fft_2d_r2c_transposing();

    // FFT backend
    void fft_1d_r2c_inplace(const std::size_t i);
    void fft_c2c_columns_inplace(const std::size_t block);
    void fft_1d_c2c_inplace(const std::size_t i);

    // transpose
    void transpose_shared_y_to_x(const std::size_t index_trans);
    void transpose_shared_x_to_y(const std::size_t index_trans);

    // static wrappers
    static void fft_1d_r2c_inplace_wrapper(naive *th, const std::size_t i);
    static void fft_1d_c2c_inplace_wrapper(naive *th, const std::size_t i);
    static void transpose_shared_y_to_x_wrapper(naive *th, const std::size_t index_trans);
    static void transpose_shared_x_to_y_wrapper(naive *th, const std::size_t index_trans);

  private:
    // parameters
    std::size_t dim_r_y_, dim_c_y_, dim_c_x_;
    // 1D adapters
    // must precede the plans: destroyed after them
    hpxfft::util::fftw_adapter::cleanup_guard fftw_cleanup_guard_;
    hpxfft::util::fftw_adapter::r2c_1d fft_r2c_adapter_;
    hpxfft::util::fftw_adapter::c2c_1d fft_c2c_adapter_;
    // strided c2c plans of the columns (strided strategy)
    hpxfft::util::strided_columns fft_c2c_columns_;
    // columns are transformed through transposes (the transposed copy exists only then)
    bool transposing_ = false;
    // value vectors
    vector_2d values_vec_;
    vector_2d trans_values_vec_;
    // time measurement
    hpx::chrono::high_resolution_timer t_ = hpx::chrono::high_resolution_timer();
    std::map<std::string, real> measurements_;
    // future vectors
    vector_future r2c_futures_;
    vector_future trans_y_to_x_futures_;
    vector_future c2c_futures_;
    vector_future trans_x_to_y_futures_;
    // set by a successful initialize, cleared by the transform (initialize + one transform per object)
    bool ready_ = false;
};
}  // namespace hpxfft::fft2D::shared
#endif  // hpxfft_shared_naive_H_INCLUDED

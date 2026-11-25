#pragma once
#ifndef hpxfft_shared_loop_H_INCLUDED
#define hpxfft_shared_loop_H_INCLUDED

#include "../../util/adapter_fftw.hpp"
#include "../../util/measurement.hpp"  // for hpxfft::util::get_measurement
#include "../../util/real.hpp"
#include "../../util/vector_2d.hpp"              // for hpxfft::util::vector_2d
#include <hpx/timing/high_resolution_timer.hpp>  // for hpx::chrono::high_resolution_timer

namespace hpxfft::fft2D::shared
{
using vector_2d = hpxfft::util::vector_2d<real>;

struct loop
{
  public:
    loop() = default;

    // How the columns are transformed: strided in place (no extra memory), or through tiled transposes into a second
    // array. automatic picks strided plans unless one column (n_row complex values) exceeds the L2 cache, where the
    // strided gather and scatter lose to the transposes (measured on buran: 2D 65536^2 with 32 threads takes 5.2 s
    // strided and 3.4 s tiled, 32768^2 takes 0.40 s strided and 0.79 s tiled).
    enum class column_strategy { automatic, strided, tiled };

    // ny: number of real values per row; 0 derives it from the row length as 2 * (n_col / 2 - 1)
    void initialize(vector_2d values_vec,
                    const std::string PLAN_FLAG,
                    const std::size_t ny = 0,
                    const column_strategy strategy = column_strategy::automatic);

    // One transform per initialize: the result is moved out of the object, so calling a transform (par or seq) again
    // without a new initialize throws std::logic_error.
    vector_2d fft_2d_r2c_par();

    vector_2d fft_2d_r2c_seq();

    real get_measurement(const std::string &name) const;

    void write_plans_to_file(std::string file_path);

  private:
    // FFT backend
    vector_2d fft_2d_r2c(const bool parallel);
    void fft_1d_r2c_inplace(const std::size_t i);
    void fft_c2c_columns_inplace(const std::size_t block);
    void fft_1d_c2c_inplace(const std::size_t i);
    // transpose of one tile of transpose_tile columns of the source (see util/transpose.hpp)
    void transpose_shared_y_to_x(const std::size_t tile);
    void transpose_shared_x_to_y(const std::size_t tile);

  private:
    // parameters
    std::size_t dim_r_y_, dim_c_y_, dim_c_x_;
    // 1D adapters
    // must precede the plans: destroyed after them
    hpxfft::util::fftw_adapter::cleanup_guard fftw_cleanup_guard_;
    hpxfft::util::fftw_adapter::r2c_1d fft_r2c_adapter_;
    // strided c2c plans of a block of columns and of the remaining columns (unplanned if there are none)
    hpxfft::util::fftw_adapter::c2c_many fft_c2c_columns_;
    hpxfft::util::fftw_adapter::c2c_many fft_c2c_tail_;
    // contiguous c2c plan of the transposed rows (tiled strategy only)
    hpxfft::util::fftw_adapter::c2c_1d fft_c2c_adapter_;
    // value vectors; the transposed copy exists only with the tiled strategy
    vector_2d values_vec_;
    vector_2d trans_values_vec_;
    bool tiled_ = false;
    // time measurement
    hpx::chrono::high_resolution_timer t_ = hpx::chrono::high_resolution_timer();
    std::map<std::string, real> measurements_;
    // set by a successful initialize, cleared by the transform (initialize + one transform per object)
    bool ready_ = false;
};
}  // namespace hpxfft::fft2D::shared
#endif  // hpxfft_shared_loop_H_INCLUDED

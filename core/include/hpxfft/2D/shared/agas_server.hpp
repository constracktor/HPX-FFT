#pragma once
#ifndef hpxfft_shared_agas_server_H_INCLUDED
#define hpxfft_shared_agas_server_H_INCLUDED

#include "../../util/adapter_fftw.hpp"
#include "../../util/real.hpp"
#include "../../util/strided_columns.hpp"
#include "../../util/vector_2d.hpp"  // for hpxfft::util::vector_2d
#include <hpx/future.hpp>
#include <hpx/include/actions.hpp>
#include <hpx/include/components.hpp>
#include <hpx/timing/high_resolution_timer.hpp>  // for hpx::chrono::high_resolution_timer

namespace hpxfft::fft2D::shared
{
using vector_2d = hpxfft::util::vector_2d<real>;

struct agas_server : hpx::components::component_base<agas_server>
{
    typedef std::vector<hpx::future<void>> vector_future;

  public:
    agas_server() = default;

    // ny: number of real values per row (even or odd); 0 derives the even length 2 * (n_col / 2 - 1) from the row
    // length. Throws std::invalid_argument if ny / 2 + 1 does not match the n_col / 2 complex values of a row.
    // strategy: see hpxfft::util::column_strategy (strided plans in place, or the transposes of this variant)
    void initialize(vector_2d values_vec,
                    const std::string PLAN_FLAG,
                    const std::size_t ny = 0,
                    const hpxfft::util::column_strategy strategy = hpxfft::util::column_strategy::automatic);

    // One transform per initialize: the result is moved out of the object, so calling the transform again without a
    // new initialize throws std::logic_error.
    vector_2d fft_2d_r2c();

    // actions of the public member functions (registered as hpxfft_fft2D_shared_agas_*)
    HPX_DEFINE_COMPONENT_ACTION(agas_server, initialize, initialize_action)
    HPX_DEFINE_COMPONENT_ACTION(agas_server, fft_2d_r2c, fft_2d_r2c_action)

  private:
    // the two ways to transform the columns
    vector_2d fft_2d_r2c_strided();
    vector_2d fft_2d_r2c_transposing();

    // FFT backend
    void fft_1d_r2c_inplace(const std::size_t i);
    HPX_DEFINE_COMPONENT_ACTION(agas_server, fft_1d_r2c_inplace, fft_1d_r2c_inplace_action)
    void fft_c2c_columns_inplace(const std::size_t block);
    HPX_DEFINE_COMPONENT_ACTION(agas_server, fft_c2c_columns_inplace, fft_c2c_columns_inplace_action)
    void fft_1d_c2c_inplace(const std::size_t tile);
    HPX_DEFINE_COMPONENT_ACTION(agas_server, fft_1d_c2c_inplace, fft_1d_c2c_inplace_action)

    // transpose
    void transpose_shared_y_to_x(const std::size_t index);
    HPX_DEFINE_COMPONENT_ACTION(agas_server, transpose_shared_y_to_x, transpose_shared_y_to_x_action)
    void transpose_shared_x_to_y(const std::size_t index_trans);
    HPX_DEFINE_COMPONENT_ACTION(agas_server, transpose_shared_x_to_y, transpose_shared_x_to_y_action)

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
    // future vectors
    vector_future r2c_futures_;
    std::vector<hpx::shared_future<void>> trans_y_to_x_futures_;
    vector_future c2c_futures_;
    vector_future trans_x_to_y_futures_;
    // set by a successful initialize, cleared by the transform (initialize + one transform per object)
    bool ready_ = false;
};

}  // namespace hpxfft::fft2D::shared

HPX_REGISTER_ACTION_DECLARATION(hpxfft::fft2D::shared::agas_server::initialize_action,
                                hpxfft_fft2D_shared_agas_initialize_action)
HPX_REGISTER_ACTION_DECLARATION(hpxfft::fft2D::shared::agas_server::fft_2d_r2c_action,
                                hpxfft_fft2D_shared_agas_fft_2d_r2c_action)

#endif  // hpxfft_shared_agas_server_H_INCLUDED

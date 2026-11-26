#pragma once
#ifndef hpxfft_shared_base_3D_H_INCLUDED
#define hpxfft_shared_base_3D_H_INCLUDED

#include "../../util/adapter_fftw.hpp"
#include "../../util/measurement.hpp"  // for hpxfft::util::get_measurement
#include "../../util/real.hpp"
#include "../../util/vector_3d.hpp"              // for hpxfft::util::vector_3d
#include <hpx/timing/high_resolution_timer.hpp>  // for hpx::chrono::high_resolution_timer

namespace hpxfft::fft3D::shared
{
using vector_3d = hpxfft::util::vector_3d<real>;

struct base
{
  public:
    base() = default;

    real get_measurement(const std::string &name) const;

  protected:
    // Common initialization of the shared variants: takes the data and creates the plans. The y and x transforms run
    // in place through FFTW's strided batched plans (see c2c_many), so there are no permutations. `what` names the
    // class in error messages. Throws std::invalid_argument for an odd n_z (the strided plans address rows in whole
    // complex values) or strides above INT_MAX / 2 (FFTW doubles them internally).
    void initialize_strided(vector_3d values_vec, const std::string &plan_flag, const std::size_t nz, const char *what);

    // FFT backend
    void fft_1d_r2c_inplace(const std::size_t i, const std::size_t j);
    // c2c in y-direction of the x-slice i, in place: all z columns at once, stride one row of the slice
    void fft_c2c_y_slice_inplace(const std::size_t i);
    // c2c in x-direction of the y-slice j, in place: all z columns at once, stride one x-slice
    void fft_c2c_x_slice_inplace(const std::size_t j);

    void write_strided_plans(FILE *stream);

  protected:
    // prarameters
    std::size_t dim_r_z_, dim_c_z_, dim_c_y_, dim_c_x_;
    // must precede the plans: destroyed after them
    hpxfft::util::fftw_adapter::cleanup_guard fftw_cleanup_guard_;
    // IMPORTANT: declare r2c adapter before c2c so r2c destructor is called after c2c
    hpxfft::util::fftw_adapter::r2c_1d fftw_r2c_adapter_dir_z_;
    // strided c2c plans of one x-slice (direction y) and of one y-slice (direction x)
    hpxfft::util::fftw_adapter::c2c_many fft_c2c_y_slice_;
    hpxfft::util::fftw_adapter::c2c_many fft_c2c_x_slice_;
    // value vector
    vector_3d values_vec_;
    // time measurement
    hpx::chrono::high_resolution_timer t_ = hpx::chrono::high_resolution_timer();
    std::map<std::string, real> measurements_;
    // set by a successful initialize, cleared by the transform (initialize + one transform per object)
    bool ready_ = false;
};

inline real hpxfft::fft3D::shared::base::get_measurement(const std::string &name) const
{
    return hpxfft::util::get_measurement(measurements_, name);
}

inline void hpxfft::fft3D::shared::base::fft_1d_r2c_inplace(const std::size_t i, const std::size_t j)
{
    fftw_r2c_adapter_dir_z_.execute(
        values_vec_.vector_z(i, j), reinterpret_cast<fftw_complex *>(values_vec_.vector_z(i, j)));
}
}  // namespace hpxfft::fft3D::shared
#endif  // hpxfft_shared_3D_H_INCLUDED

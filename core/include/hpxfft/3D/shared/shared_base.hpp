#pragma once
#ifndef hpxfft_shared_base_3D_H_INCLUDED
#define hpxfft_shared_base_3D_H_INCLUDED

#include "../../util/adapter_fftw.hpp"
#include "../../util/measurement.hpp"  // for hpxfft::util::get_measurement
#include "../../util/real.hpp"
#include "../../util/transpose.hpp"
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
    // FFT backend
    void fft_1d_r2c_inplace(const std::size_t i, const std::size_t j);
    void fft_1d_c2c_y_inplace(const std::size_t i, const std::size_t j);
    void fft_1d_c2c_x_inplace(const std::size_t i, const std::size_t j);

    // permute
    void permute_shared_x_z_y(const std::size_t slice_x);
    void permute_shared_z_y_x(const std::size_t slice_y);
    void permute_shared_z_x_y(const std::size_t slice_z);

  protected:
    // prarameters
    std::size_t dim_r_z_, dim_c_z_, dim_c_y_, dim_c_x_;
    // must precede the plans: destroyed after them
    hpxfft::util::fftw_adapter::cleanup_guard fftw_cleanup_guard_;
    // IMPORTANT: declare r2c adapter before c2c so r2c destructor is called after c2c
    hpxfft::util::fftw_adapter::r2c_1d fftw_r2c_adapter_dir_z_;
    hpxfft::util::fftw_adapter::c2c_1d fftw_c2c_adapter_dir_y_;
    hpxfft::util::fftw_adapter::c2c_1d fftw_c2c_adapter_dir_x_;
    // value vectors
    vector_3d values_vec_;
    vector_3d permuted_vec_;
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

inline void hpxfft::fft3D::shared::base::fft_1d_c2c_y_inplace(const std::size_t i, const std::size_t j)
{
    fftw_c2c_adapter_dir_y_.execute(reinterpret_cast<fftw_complex *>(permuted_vec_.vector_z(i, j)),
                                    reinterpret_cast<fftw_complex *>(permuted_vec_.vector_z(i, j)));
}

inline void hpxfft::fft3D::shared::base::fft_1d_c2c_x_inplace(const std::size_t i, const std::size_t j)
{
    fftw_c2c_adapter_dir_x_.execute(reinterpret_cast<fftw_complex *>(values_vec_.vector_z(i, j)),
                                    reinterpret_cast<fftw_complex *>(values_vec_.vector_z(i, j)));
}

// Each permutation is a transpose of one 2D slice of complex values, done in tiles (see transpose_complex).
inline void hpxfft::fft3D::shared::base::permute_shared_x_z_y(const std::size_t slice_x)
{
    // permuted(slice_x, z, y) = values(slice_x, y, z)
    const std::size_t n_y = values_vec_.n_y();
    const std::size_t n_z_c = values_vec_.n_z() / 2;
    hpxfft::util::transpose_complex(
        &values_vec_(slice_x, 0, 0), values_vec_.n_z(), &permuted_vec_(slice_x, 0, 0), permuted_vec_.n_z(), n_y, n_z_c);
}

inline void hpxfft::fft3D::shared::base::permute_shared_z_y_x(const std::size_t slice_y)
{
    // values(z, slice_y, x) = permuted(x, slice_y, z)
    const std::size_t n_x = permuted_vec_.n_x();
    const std::size_t n_z_c = permuted_vec_.n_z() / 2;
    hpxfft::util::transpose_complex(
        &permuted_vec_(0, slice_y, 0),
        permuted_vec_.n_y() * permuted_vec_.n_z(),
        &values_vec_(0, slice_y, 0),
        values_vec_.n_y() * values_vec_.n_z(),
        n_x,
        n_z_c);
}

inline void hpxfft::fft3D::shared::base::permute_shared_z_x_y(const std::size_t slice_x)
{
    // permuted(z, slice_x, y) = values(slice_x, y, z)
    const std::size_t n_y = values_vec_.n_y();
    const std::size_t n_z_c = values_vec_.n_z() / 2;
    hpxfft::util::transpose_complex(
        &values_vec_(slice_x, 0, 0),
        values_vec_.n_z(),
        &permuted_vec_(0, slice_x, 0),
        permuted_vec_.n_y() * permuted_vec_.n_z(),
        n_y,
        n_z_c);
}
}  // namespace hpxfft::fft3D::shared
#endif  // hpxfft_shared_3D_H_INCLUDED

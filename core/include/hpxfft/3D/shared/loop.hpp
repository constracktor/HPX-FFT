#pragma once
#ifndef hpxfft_shared_loop_3D_H_INCLUDED
#define hpxfft_shared_loop_3D_H_INCLUDED

#include "../../util/real.hpp"
#include "../../util/vector_3d.hpp"  // for hpxfft::util::vector_3d
#include "shared_base.hpp"
#include <hpx/parallel/algorithms/for_loop.hpp>
#include <hpx/timing/high_resolution_timer.hpp>  // for hpx::chrono::high_resolution_timer

namespace hpxfft::fft3D::shared
{
using vector_3d = hpxfft::util::vector_3d<real>;

struct loop : public base
{
  public:
    loop() = default;

    // nz: number of real values per row; 0 derives it from the row length as 2 * (n_z / 2 - 1)
    void initialize(vector_3d values_vec, const std::string PLAN_FLAG, const std::size_t nz = 0);

    // One transform per initialize: the result is moved out of the object, so calling a transform (par or seq) again
    // without a new initialize throws std::logic_error.
    vector_3d fft_3d_r2c_par();

    vector_3d fft_3d_r2c_seq();

    void write_plans_to_file(std::string file_path);

  private:
    void fft_c2c_y_slice_inplace(const std::size_t i);
    void fft_c2c_x_slice_inplace(const std::size_t j);

    // strided c2c plans of one x-slice (direction y) and of one y-slice (direction x)
    hpxfft::util::fftw_adapter::c2c_many fft_c2c_y_slice_;
    hpxfft::util::fftw_adapter::c2c_many fft_c2c_x_slice_;
};
}  // namespace hpxfft::fft3D::shared
#endif  // hpxfft_shared_loop_3D_H_INCLUDED

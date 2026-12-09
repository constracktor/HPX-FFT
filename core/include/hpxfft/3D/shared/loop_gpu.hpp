#pragma once
#ifndef hpxfft_shared_loop_gpu_3D_H_INCLUDED
#define hpxfft_shared_loop_gpu_3D_H_INCLUDED

#include "../../util/adapter_cufft.hpp"
#include "../../util/cuda_polling.hpp"
#include "../../util/cuda_stream.hpp"
#include "../../util/device_buffer.hpp"
#include "../../util/measurement.hpp"  // for hpxfft::util::get_measurement
#include "../../util/real.hpp"
#include "../../util/vector_3d.hpp"  // for hpxfft::util::vector_3d
#include <hpx/future.hpp>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace hpxfft::fft3D::shared
{
// 3D real-to-complex FFT on one GPU with cuFFT, in place on the layout of the CPU classes: nx x ny x (2 * (nz / 2 + 1))
// doubles, z contiguous. The transforms are batched cuFFT plans without any transpose: r2c of all rows in z, c2c in y
// (strided, one execution per x plane), c2c in x (strided, one plan for all (y, z)).
struct loop_gpu
{
  public:
    using vector_3d = hpxfft::util::vector_3d<real>;

    loop_gpu() = default;

    // true (default): one fused cuFFT 3D plan (first_fftw is the whole transform, second_fftw and third_fftw are 0);
    // false: separate batched plans of z, y and x. It applies from the next initialize on; changing it between
    // initialize and the end of the transform throws std::logic_error (the plans of that transform are made).
    void set_fused_plan(bool fused)
    {
        if (fused != fused_ && ready_)
        {
            throw std::logic_error("set_fused_plan of the 3D shared GPU loop: the plans of the pending transform are "
                                   "already made (call it before initialize)");
        }
        fused_ = fused;
    }

    // nz: number of real values per row; 0 derives it from the row length as 2 * (n_z / 2 - 1).
    // device: CUDA device (-1: the current one). PLAN_FLAG is accepted for parity with the CPU classes.
    void initialize(vector_3d values_vec, const std::string PLAN_FLAG, const std::size_t nz = 0, const int device = -1);

    // Host in, host out; one transform per initialize (std::logic_error otherwise).
    vector_3d fft_3d_r2c();

    // Device resident variant: upload() copies the input of initialize to the GPU, fft_3d_r2c_device() transforms it
    // there and download() brings the result back; the three steps are asynchronous on the stream of the object and
    // ordered by it. The futures become ready when the stream has passed the step. Every fft_3d_r2c_device needs its
    // own upload (the transform is in place: a second one without upload throws std::logic_error); upload may be
    // repeated, it copies the input of initialize again. The future of download owns the result and the timings it
    // records: the object may be destroyed before it is ready.
    hpx::future<void> upload();
    hpx::future<void> fft_3d_r2c_device();
    hpx::future<vector_3d> download();

    // keys: plan, plan_flops, h2d, first_fftw (z), second_fftw (y), third_fftw (x), d2h, total (CUDA events)
    real get_measurement(const std::string &name) const;

    void write_plans_to_file(std::string file_path);

  private:
    std::size_t dim_c_x_ = 0, dim_c_y_ = 0, dim_r_z_ = 0, dim_c_z_ = 0;
    int device_ = -1;
    // order matters: the stream outlives the buffers and plans enqueued on it
    hpxfft::util::cuda_stream stream_;
    hpxfft::util::cufft_adapter::r2c_nd fft_nd_;
    hpxfft::util::cufft_adapter::r2c_many fft_z_;
    hpxfft::util::cufft_adapter::c2c_many fft_y_, fft_x_;
    hpxfft::util::device_buffer<char> work_area_;
    hpxfft::util::device_buffer<double> d_values_;
    vector_3d host_values_;
    hpxfft::util::cuda_event ev_start_, ev_h2d_, ev_z_, ev_y_, ev_x_, ev_d2h_;
    // shared with the continuation of download (it records the timings, possibly after the object is gone)
    std::shared_ptr<std::map<std::string, real>> measurements_ = std::make_shared<std::map<std::string, real>>();
    hpxfft::util::cuda_polling polling_;
    bool fused_ = true;
    // the mode of the plans the last initialize made (fused_ may change after the transform)
    bool fused_planned_ = true;
    bool ready_ = false;
    bool uploaded_ = false;
    bool transformed_ = false;
};
}  // namespace hpxfft::fft3D::shared
#endif  // hpxfft_shared_loop_gpu_3D_H_INCLUDED

#pragma once
#ifndef hpxfft_shared_loop_gpu_H_INCLUDED
#define hpxfft_shared_loop_gpu_H_INCLUDED

#include "../../util/adapter_cufft.hpp"
#include "../../util/cuda_polling.hpp"
#include "../../util/cuda_stream.hpp"
#include "../../util/device_buffer.hpp"
#include "../../util/device_vector_2d.hpp"
#include "../../util/measurement.hpp"  // for hpxfft::util::get_measurement
#include "../../util/real.hpp"
#include "../../util/vector_2d.hpp"  // for hpxfft::util::vector_2d
#include <hpx/future.hpp>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace hpxfft::fft2D::shared
{
// 2D real-to-complex FFT on one GPU with cuFFT: r2c transforms of the rows, c2c transforms of the columns, both as one
// batched cuFFT plan each. The columns are transformed in place with a strided plan, so no transpose is needed. The
// input and output layout is the one of the CPU loop: nx rows of 2 * (ny / 2 + 1) doubles (padded real input, then the
// interleaved complex result in place).
struct loop_gpu
{
  public:
    using vector_2d = hpxfft::util::vector_2d<real>;

    loop_gpu() = default;

    // true (default): one fused cuFFT 2D plan (the speed of cufftPlan2d; first_fftw is the whole transform, second_fftw
    // is 0); false: separate batched plans of the rows and of the columns. Call it before initialize: the plans are
    // made there. Changing it between initialize and the end of the transform (download) throws std::logic_error; a
    // change after the transform applies from the next initialize on.
    void set_fused_plan(bool fused)
    {
        if (fused != fused_ && (ready_ || uploaded_ || transformed_))
        {
            throw std::logic_error("set_fused_plan of the 2D shared GPU loop: the plans of the pending transform are "
                                   "already made (call it before initialize)");
        }
        fused_ = fused;
    }

    // ny: number of real values per row; 0 derives it from the row length as 2 * (n_col / 2 - 1).
    // device: CUDA device (-1: the current one). PLAN_FLAG is accepted for parity with the CPU classes; cuFFT plans
    // are not tuned by measuring.
    void initialize(vector_2d values_vec, const std::string PLAN_FLAG, const std::size_t ny = 0, const int device = -1);

    // Host in, host out: copies the data to the GPU, transforms it and copies the result back. One transform per
    // initialize, like the CPU classes (a second call without initialize throws std::logic_error).
    vector_2d fft_2d_r2c();

    // Device resident variant: upload() copies the input to the GPU, fft_2d_r2c_device() transforms it there and
    // download() brings the result back; the three steps are asynchronous on the stream of the object and ordered by
    // it. The futures become ready when the stream has passed the step. Every fft_2d_r2c_device needs its own upload
    // (the transform is in place: a second one without upload throws std::logic_error); upload may be repeated, it
    // copies the input of initialize again. The future of download owns the result and the timings it records: the
    // object may be destroyed before it is ready.
    hpx::future<void> upload();
    hpx::future<void> fft_2d_r2c_device();
    hpx::future<vector_2d> download();

    // keys: plan, plan_flops, h2d, first_fftw, second_fftw, d2h, total (GPU timings from CUDA events)
    real get_measurement(const std::string &name) const;

    void write_plans_to_file(std::string file_path);

  private:
    std::size_t dim_r_y_ = 0, dim_c_y_ = 0, dim_c_x_ = 0;
    int device_ = -1;
    // order matters: the stream outlives the buffers and plans that were enqueued on it
    hpxfft::util::cuda_stream stream_;
    hpxfft::util::cufft_adapter::r2c_nd fft_nd_;
    hpxfft::util::cufft_adapter::r2c_many fft_r2c_;
    hpxfft::util::cufft_adapter::c2c_many fft_c2c_;
    hpxfft::util::device_buffer<char> work_area_;
    hpxfft::util::device_vector_2d<real> device_values_;
    vector_2d host_values_;
    hpxfft::util::cuda_event ev_start_, ev_h2d_, ev_first_, ev_second_, ev_d2h_;
    // shared with the continuation of download (it records the timings, possibly after the object is gone)
    std::shared_ptr<std::map<std::string, real>> measurements_ = std::make_shared<std::map<std::string, real>>();
    hpxfft::util::cuda_polling polling_;
    bool fused_ = true;
    // the value of fused_ the plans were made with
    bool fused_planned_ = true;
    bool ready_ = false;
    bool uploaded_ = false;
    bool transformed_ = false;
};
}  // namespace hpxfft::fft2D::shared
#endif  // hpxfft_shared_loop_gpu_H_INCLUDED

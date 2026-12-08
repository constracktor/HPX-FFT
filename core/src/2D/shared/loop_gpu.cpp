#include "../../../include/hpxfft/2D/shared/loop_gpu.hpp"

#include "../../../include/hpxfft/util/real_length.hpp"
#include "../../../include/hpxfft/util/strided_columns.hpp"
#include "../../../include/hpxfft/util/transform_guard.hpp"
#include <algorithm>
#include <hpx/async_cuda/cuda_future.hpp>
#include <stdexcept>

// initialization
void hpxfft::fft2D::shared::loop_gpu::initialize(
    vector_2d values_vec, const std::string /*PLAN_FLAG*/, const std::size_t ny, const int device)
{
    // a failed initialize leaves the object without a transform to run
    ready_ = false;
    uploaded_ = false;
    transformed_ = false;
    host_values_ = std::move(values_vec);
    hpxfft::util::check_strided_shape_2d(host_values_.n_row(), host_values_.n_col(), "the 2D shared GPU loop");
    dim_c_x_ = host_values_.n_row();
    dim_c_y_ = host_values_.n_col() / 2;
    dim_r_y_ = hpxfft::util::real_length(dim_c_y_, ny, "ny");
    if (device >= 0)
    {
        device_ = device;
    }
    else
    {
        HPXFFT_CUDA_CHECK(cudaGetDevice(&device_));
    }
    // the device is current only while this object works (no HPX suspension in between): the worker thread keeps the
    // device it had for other objects
    const hpxfft::util::device_guard guard(device_);
    // the GPU resources of a previous initialize go first (plans before the stream they ran on)
    fft_nd_ = hpxfft::util::cufft_adapter::r2c_nd();
    fft_r2c_ = hpxfft::util::cufft_adapter::r2c_many();
    fft_c2c_ = hpxfft::util::cufft_adapter::c2c_many();
    work_area_ = hpxfft::util::device_buffer<char>();
    device_values_ = hpxfft::util::device_vector_2d<real>();
    stream_ = hpxfft::util::cuda_stream(true);
    ev_start_ = hpxfft::util::cuda_event(true);
    ev_h2d_ = hpxfft::util::cuda_event(true);
    ev_first_ = hpxfft::util::cuda_event(true);
    ev_second_ = hpxfft::util::cuda_event(true);
    ev_d2h_ = hpxfft::util::cuda_event(true);
    if (!polling_)
    {
        // futures of CUDA events need the polling loop (HPX masters before the automatic polling)
        polling_ = hpxfft::util::cuda_polling::acquire();
    }
    // plans
    hpx::chrono::high_resolution_timer t;
    // every value checked to fit the int of the plan API
    using hpxfft::util::cufft_adapter::plan_int;
    constexpr const char *what = "the 2D shared GPU loop";
    if (fused_)
    {
        // one 2D plan of the whole transform: nx x ny real values, in place on the padded rows
        const int dims[2] = { plan_int(dim_c_x_, what), plan_int(dim_r_y_, what) };
        fft_nd_.plan(2, dims, stream_.get());
        if (fft_nd_.work_size() > 0)
        {
            work_area_ = hpxfft::util::device_buffer<char>(fft_nd_.work_size(), stream_.get());
            fft_nd_.set_work_area(work_area_.data());
        }
    }
    else
    {
        // r2c in y-direction on the padded rows (in place): 2 * dim_c_y doubles apart, dim_c_y complex values apart
        fft_r2c_.plan(plan_int(dim_r_y_, what),
                      plan_int(dim_c_x_, what),
                      1,
                      plan_int(2 * dim_c_y_, what),
                      1,
                      plan_int(dim_c_y_, what),
                      stream_.get());
        // c2c in x-direction: the columns, dim_c_y_ complex values apart, adjacent columns adjacent in memory
        fft_c2c_.plan(plan_int(dim_c_x_, what),
                      plan_int(dim_c_y_, what),
                      plan_int(dim_c_y_, what),
                      1,
                      hpxfft::util::cufft_adapter::direction::forward,
                      stream_.get());
        // one work area for both plans (they run one after the other on the same stream)
        const std::size_t work_bytes = std::max(fft_r2c_.work_size(), fft_c2c_.work_size());
        if (work_bytes > 0)
        {
            work_area_ = hpxfft::util::device_buffer<char>(work_bytes, stream_.get());
            fft_r2c_.set_work_area(work_area_.data());
            fft_c2c_.set_work_area(work_area_.data());
        }
    }
    device_values_ = hpxfft::util::device_vector_2d<real>(host_values_.n_row(), host_values_.n_col(), stream_.get());
    HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    measurements_["plan"] = t.elapsed();
    measurements_["plan_flops"] = fused_ ? fft_nd_.flops() : fft_r2c_.flops() + fft_c2c_.flops();
    // allow one transform
    ready_ = true;
}

hpx::future<void> hpxfft::fft2D::shared::loop_gpu::upload()
{
    if (!ready_)
    {
        throw std::logic_error("upload of the 2D shared GPU loop needs a preceding initialize");
    }
    const hpxfft::util::device_guard guard(device_);
    ev_start_.record(stream_.get());
    HPXFFT_CUDA_CHECK(cudaMemcpyAsync(
        device_values_.data(),
        host_values_.data(),
        host_values_.size() * sizeof(real),
        cudaMemcpyHostToDevice,
        stream_.get()));
    ev_h2d_.record(stream_.get());
    uploaded_ = true;
    return hpx::cuda::experimental::detail::get_future_with_event(stream_.get(), device_);
}

hpx::future<void> hpxfft::fft2D::shared::loop_gpu::fft_2d_r2c_device()
{
    if (!uploaded_)
    {
        throw std::logic_error("fft_2d_r2c_device of the 2D shared GPU loop needs a preceding upload");
    }
    const hpxfft::util::device_guard guard(device_);
    auto *d_real = device_values_.data();
    auto *d_complex = reinterpret_cast<cufftDoubleComplex *>(device_values_.data());
    if (fused_)
    {
        fft_nd_.execute(d_real, d_complex);
        ev_first_.record(stream_.get());
    }
    else
    {
        fft_r2c_.execute(d_real, d_complex);
        ev_first_.record(stream_.get());
        fft_c2c_.execute(d_complex, d_complex);
    }
    ev_second_.record(stream_.get());
    transformed_ = true;
    return hpx::cuda::experimental::detail::get_future_with_event(stream_.get(), device_);
}

hpx::future<hpxfft::fft2D::shared::loop_gpu::vector_2d> hpxfft::fft2D::shared::loop_gpu::download()
{
    if (!transformed_)
    {
        throw std::logic_error("download of the 2D shared GPU loop needs a preceding fft_2d_r2c_device");
    }
    const hpxfft::util::device_guard guard(device_);
    // the transform is over: the result is moved out of the object
    ready_ = false;
    uploaded_ = false;
    transformed_ = false;
    device_values_.to_host(host_values_, stream_.get());
    ev_d2h_.record(stream_.get());
    return hpx::cuda::experimental::detail::get_future_with_event(stream_.get(), device_)
        .then(
            [this](hpx::future<void> &&f)
            {
                f.get();
                measurements_["h2d"] = hpxfft::util::cuda_event::elapsed(ev_start_, ev_h2d_);
                measurements_["first_fftw"] = hpxfft::util::cuda_event::elapsed(ev_h2d_, ev_first_);
                measurements_["second_fftw"] = hpxfft::util::cuda_event::elapsed(ev_first_, ev_second_);
                measurements_["d2h"] = hpxfft::util::cuda_event::elapsed(ev_second_, ev_d2h_);
                measurements_["total"] = hpxfft::util::cuda_event::elapsed(ev_start_, ev_d2h_);
                return std::move(host_values_);
            });
}

hpxfft::fft2D::shared::loop_gpu::vector_2d hpxfft::fft2D::shared::loop_gpu::fft_2d_r2c()
{
    hpxfft::util::begin_transform(ready_, "fft_2d_r2c of the 2D shared GPU loop");
    // the three steps run back to back on the stream: wait only once, for the last one
    ready_ = true;
    upload();
    fft_2d_r2c_device();
    return download().get();
}

hpxfft::real hpxfft::fft2D::shared::loop_gpu::get_measurement(const std::string &name) const
{
    return hpxfft::util::get_measurement(measurements_, name);
}

void hpxfft::fft2D::shared::loop_gpu::write_plans_to_file(std::string file_path)
{
    FILE *file = fopen(file_path.c_str(), "a");
    if (!file)
    {
        throw std::runtime_error("Failed to open file: " + file_path);
    }
    if (fused_)
    {
        fprintf(file, "cuFFT fused 2D plan:\n");
        fft_nd_.print_plan(file);
    }
    else
    {
        fprintf(file, "cuFFT r2c plan of the rows:\n");
        fft_r2c_.print_plan(file);
        fprintf(file, "\ncuFFT c2c plan of the columns:\n");
        fft_c2c_.print_plan(file);
    }
    fprintf(file, "\n");
    fclose(file);
}

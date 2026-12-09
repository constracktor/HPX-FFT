#include "../../../include/hpxfft/3D/shared/loop_gpu.hpp"

#include "../../../include/hpxfft/util/host_registration.hpp"
#include "../../../include/hpxfft/util/real_length.hpp"
#include "../../../include/hpxfft/util/transform_guard.hpp"
#include <algorithm>
#include <hpx/async_cuda/cuda_future.hpp>
#include <hpx/timing/high_resolution_timer.hpp>
#include <stdexcept>

void hpxfft::fft3D::shared::loop_gpu::initialize(
    vector_3d values_vec, const std::string /*PLAN_FLAG*/, const std::size_t nz, const int device)
{
    ready_ = false;
    host_values_ = std::move(values_vec);
    if (host_values_.n_z() % 2 != 0)
    {
        throw std::invalid_argument(
            "the row length of the data (2 * (nz / 2 + 1) values) must be even in the 3D shared GPU loop");
    }
    dim_c_x_ = host_values_.n_x();
    dim_c_y_ = host_values_.n_y();
    dim_c_z_ = host_values_.n_z() / 2;
    dim_r_z_ = hpxfft::util::real_length(dim_c_z_, nz, "nz");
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
    // the GPU resources of a previous initialize first
    fft_nd_ = hpxfft::util::cufft_adapter::r2c_nd();
    fft_z_ = hpxfft::util::cufft_adapter::r2c_many();
    fft_y_ = hpxfft::util::cufft_adapter::c2c_many();
    fft_x_ = hpxfft::util::cufft_adapter::c2c_many();
    work_area_ = hpxfft::util::device_buffer<char>();
    d_values_ = hpxfft::util::device_buffer<double>();
    stream_ = hpxfft::util::cuda_stream(true);
    ev_start_ = hpxfft::util::cuda_event(true);
    ev_h2d_ = hpxfft::util::cuda_event(true);
    ev_z_ = hpxfft::util::cuda_event(true);
    ev_y_ = hpxfft::util::cuda_event(true);
    ev_x_ = hpxfft::util::cuda_event(true);
    ev_d2h_ = hpxfft::util::cuda_event(true);
    if (!polling_)
    {
        polling_ = hpxfft::util::cuda_polling::acquire();
    }
    hpx::chrono::high_resolution_timer t;
    // the products in std::size_t, every value checked to fit the int of the plan API
    using hpxfft::util::cufft_adapter::plan_int;
    constexpr const char *what = "the 3D shared GPU loop";
    const std::size_t nx = dim_c_x_, ny = dim_c_y_, dcz = dim_c_z_;
    fused_planned_ = fused_;
    if (fused_planned_)
    {
        const int dims[3] = { plan_int(nx, what), plan_int(ny, what), plan_int(dim_r_z_, what) };
        fft_nd_.plan(3, dims, stream_.get());
        if (fft_nd_.work_size() > 0)
        {
            work_area_ = hpxfft::util::device_buffer<char>(fft_nd_.work_size(), stream_.get());
            fft_nd_.set_work_area(work_area_.data());
        }
    }
    else
    {
        // r2c in z-direction: all nx * ny rows at once, in place on the padded rows
        fft_z_.plan(plan_int(dim_r_z_, what),
                    plan_int(nx * ny, what),
                    1,
                    plan_int(2 * dcz, what),
                    1,
                    plan_int(dcz, what),
                    stream_.get());
        // c2c in y-direction: the dcz columns of one x plane (stride dcz); executed once per x plane
        fft_y_.plan(plan_int(ny, what),
                    plan_int(dcz, what),
                    plan_int(dcz, what),
                    1,
                    hpxfft::util::cufft_adapter::direction::forward,
                    stream_.get());
        // c2c in x-direction: all ny * dcz columns (stride ny * dcz)
        fft_x_.plan(plan_int(nx, what),
                    plan_int(ny * dcz, what),
                    plan_int(ny * dcz, what),
                    1,
                    hpxfft::util::cufft_adapter::direction::forward,
                    stream_.get());
        const std::size_t work_bytes = std::max({ fft_z_.work_size(), fft_y_.work_size(), fft_x_.work_size() });
        if (work_bytes > 0)
        {
            work_area_ = hpxfft::util::device_buffer<char>(work_bytes, stream_.get());
            fft_z_.set_work_area(work_area_.data());
            fft_y_.set_work_area(work_area_.data());
            fft_x_.set_work_area(work_area_.data());
        }
    }
    d_values_ = hpxfft::util::device_buffer<double>(host_values_.size(), stream_.get());
    HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    measurements_["plan"] = t.elapsed();
    measurements_["plan_flops"] =
        fused_planned_ ? fft_nd_.flops() : fft_z_.flops() + dim_c_x_ * fft_y_.flops() + fft_x_.flops();
    ready_ = true;
}

hpxfft::fft3D::shared::loop_gpu::vector_3d hpxfft::fft3D::shared::loop_gpu::fft_3d_r2c()
{
    hpxfft::util::begin_transform(ready_, "fft_3d_r2c of the 3D shared GPU loop");
    // page-locked for the two copies (see host_registration.hpp), until the stream is done with it
    const hpxfft::util::host_registration pinned(host_values_.data(), host_values_.size() * sizeof(real), stream_.get());
    hpx::future<void> done;
    {
        // the device only while the work is enqueued: the wait below may resume on another worker thread
        const hpxfft::util::device_guard guard(device_);
        cudaStream_t s = stream_.get();
        auto *z_values = reinterpret_cast<cufftDoubleComplex *>(d_values_.data());
        ev_start_.record(s);
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(
            d_values_.data(), host_values_.data(), host_values_.size() * sizeof(real), cudaMemcpyHostToDevice, s));
        ev_h2d_.record(s);
        if (fused_planned_)
        {
            fft_nd_.execute(d_values_.data(), z_values);
            ev_z_.record(s);
            ev_y_.record(s);
            ev_x_.record(s);
        }
        else
        {
            fft_z_.execute(d_values_.data(), z_values);
            ev_z_.record(s);
            // one execution of the y plan per x plane of dim_c_y_ * dim_c_z_ complex values
            for (std::size_t x = 0; x < dim_c_x_; ++x)
            {
                cufftDoubleComplex *plane = z_values + x * dim_c_y_ * dim_c_z_;
                fft_y_.execute(plane, plane);
            }
            ev_y_.record(s);
            fft_x_.execute(z_values, z_values);
            ev_x_.record(s);
        }
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(
            host_values_.data(), d_values_.data(), host_values_.size() * sizeof(real), cudaMemcpyDeviceToHost, s));
        ev_d2h_.record(s);
        done = hpx::cuda::experimental::detail::get_future_with_event(s, device_);
    }
    done.get();
    using ev = hpxfft::util::cuda_event;
    measurements_["h2d"] = ev::elapsed(ev_start_, ev_h2d_);
    measurements_["first_fftw"] = ev::elapsed(ev_h2d_, ev_z_);
    measurements_["second_fftw"] = ev::elapsed(ev_z_, ev_y_);
    measurements_["third_fftw"] = ev::elapsed(ev_y_, ev_x_);
    measurements_["d2h"] = ev::elapsed(ev_x_, ev_d2h_);
    measurements_["total"] = ev::elapsed(ev_start_, ev_d2h_);
    return std::move(host_values_);
}

hpxfft::real hpxfft::fft3D::shared::loop_gpu::get_measurement(const std::string &name) const
{
    return hpxfft::util::get_measurement(measurements_, name);
}

void hpxfft::fft3D::shared::loop_gpu::write_plans_to_file(std::string file_path)
{
    FILE *file = fopen(file_path.c_str(), "a");
    if (!file)
    {
        throw std::runtime_error("Failed to open file: " + file_path);
    }
    if (fused_planned_)
    {
        fprintf(file, "cuFFT fused 3D plan:\n");
        fft_nd_.print_plan(file);
    }
    else
    {
        fprintf(file, "cuFFT r2c plan of the rows (z):\n");
        fft_z_.print_plan(file);
        fprintf(file, "\ncuFFT c2c plan of the columns in y (per x plane):\n");
        fft_y_.print_plan(file);
        fprintf(file, "\ncuFFT c2c plan of the columns in x:\n");
        fft_x_.print_plan(file);
    }
    fprintf(file, "\n");
    fclose(file);
}

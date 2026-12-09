#include "../../../include/hpxfft/3D/distributed/loop_gpu.hpp"
#include "../../../include/hpxfft/util/adapter_cufft.hpp"
#include "../../../include/hpxfft/util/blocks.hpp"
#include "../../../include/hpxfft/util/check_shape.hpp"
#include "../../../include/hpxfft/util/comm_basename.hpp"
#include "../../../include/hpxfft/util/comm_flag.hpp"
#include "../../../include/hpxfft/util/cuda_polling.hpp"
#include "../../../include/hpxfft/util/cuda_stream.hpp"
#include "../../../include/hpxfft/util/device_buffer.hpp"
#include "../../../include/hpxfft/util/device_exchange.hpp"
#include "../../../include/hpxfft/util/gpu_kernels.hpp"
#include "../../../include/hpxfft/util/host_registration.hpp"
#include "../../../include/hpxfft/util/measurement.hpp"
#include "../../../include/hpxfft/util/real_length.hpp"
#include <cmath>
#include <hpx/hpx_init.hpp>
#include <hpx/timing/high_resolution_timer.hpp>
#include <optional>

using hpxfft::util::as_double2;
using hpxfft::util::comm_row_t;
using hpxfft::util::make_row;

// Layout of a transform (x, y, z are the global dimensions, xl, yl the local blocks, zl the z block of this locality,
// zo the z offsets; pos_x, pos_y the position in the q x q grid):
//   d_in  (xl, yl, dcz)  input; z transform (padded r2c in place)
//   exchange A within the group of the same pos_x (index pos_y): z blocks out, y blocks in
//   d_a   (xl, zl, ny)   y transform (contiguous)
//   exchange B within the group of the same pos_y (index pos_x): y blocks out, x blocks in
//   d_b   (yl, zl, nx)   x transform (contiguous); the transposed output
//   exchange B back, exchange A back to d_in (natural output)
struct hpxfft::fft3D::distributed::pencil_gpu::impl
{
    std::size_t xl = 0, yl = 0, nx = 0, ny = 0, dcz = 0, nz_real = 0, zl = 0;
    std::size_t q = 0, pos_x = 0, pos_y = 0;
    std::vector<std::size_t> z_offsets;
    std::size_t this_locality = 0;
    int device = 0;
    bool all_to_all = false;
    bool ready = false;
    bool initialized = false;
    bool transposed_out_at_initialize = false;
    hpxfft::util::cuda_stream stream;
    hpxfft::util::cufft_adapter::r2c_many fft_z;
    hpxfft::util::cufft_adapter::c2c_many fft_y, fft_x;
    hpxfft::util::device_buffer<char> work_area;
    hpxfft::util::device_buffer<double2> d_in, d_a, d_b;
    vector_3d host_values;
    std::vector<hpxfft::util::cuda_event> ev;
    std::map<std::string, real> measurements;
    hpxfft::util::cuda_polling polling;
    std::optional<hpx::distributed::barrier> barrier;  // after the upload, see set_synchronize_after_upload
    hpxfft::util::device_exchange ex_a, ex_b;
    hpx::chrono::high_resolution_timer t = hpx::chrono::high_resolution_timer();

    void set_device() const { HPXFFT_CUDA_CHECK(cudaSetDevice(device)); }
};

hpxfft::fft3D::distributed::pencil_gpu::pencil_gpu() :
    impl_(std::make_unique<impl>())
{ }

hpxfft::fft3D::distributed::pencil_gpu::~pencil_gpu() = default;
hpxfft::fft3D::distributed::pencil_gpu::pencil_gpu(pencil_gpu &&) noexcept = default;
hpxfft::fft3D::distributed::pencil_gpu &
hpxfft::fft3D::distributed::pencil_gpu::operator=(pencil_gpu &&) noexcept = default;

std::size_t hpxfft::fft3D::distributed::pencil_gpu::local_z_count() const
{
    hpxfft::util::require_initialized(impl_->initialized, "local_z_count of the 3D GPU pencil");
    return impl_->zl;
}

std::size_t hpxfft::fft3D::distributed::pencil_gpu::local_z_offset() const
{
    hpxfft::util::require_initialized(impl_->initialized, "local_z_offset of the 3D GPU pencil");
    return impl_->z_offsets[impl_->pos_y];
}

std::size_t hpxfft::fft3D::distributed::pencil_gpu::local_y_count() const
{
    hpxfft::util::require_initialized(impl_->initialized, "local_y_count of the 3D GPU pencil");
    return impl_->yl;
}

std::size_t hpxfft::fft3D::distributed::pencil_gpu::local_y_offset() const
{
    hpxfft::util::require_initialized(impl_->initialized, "local_y_offset of the 3D GPU pencil");
    return impl_->pos_x * impl_->yl;
}

hpxfft::real hpxfft::fft3D::distributed::pencil_gpu::get_measurement(const std::string &name) const
{
    return hpxfft::util::get_measurement(impl_->measurements, name);
}

void hpxfft::fft3D::distributed::pencil_gpu::initialize(
    vector_3d values_vec,
    const std::string COMM_FLAG,
    const std::string /*PLAN_FLAG*/,
    const std::size_t nz,
    const int device)
{
    impl &m = *impl_;
    m.ready = false;
    m.initialized = false;
    hpxfft::util::check_comm_flag(COMM_FLAG, { "p2p", "all_to_all", "mailbox" }, "the 3D GPU pencil");
    const std::string basename_prefix = hpxfft::util::unique_basename_prefix("hpxfft/pencil_gpu/");
    m.host_values = std::move(values_vec);
    hpxfft::util::check_equal_local_shape({ m.host_values.n_x(), m.host_values.n_y(), m.host_values.n_z() });
    m.this_locality = hpx::get_locality_id();
    const std::size_t num_localities = hpx::get_num_localities(hpx::launch::sync);
    m.q = static_cast<std::size_t>(std::sqrt(static_cast<double>(num_localities)) + 0.5);
    if (m.q * m.q != num_localities)
    {
        throw std::invalid_argument("Number of localities must be a square number using pencil decomposition");
    }
    m.xl = m.host_values.n_x();
    m.yl = m.host_values.n_y();
    m.nx = m.xl * m.q;
    m.ny = m.yl * m.q;
    if (m.host_values.n_z() % 2 != 0)
    {
        throw std::invalid_argument("the row length of the data (2 * (nz / 2 + 1) values) must be even");
    }
    m.dcz = m.host_values.n_z() / 2;
    m.nz_real = hpxfft::util::real_length(m.dcz, nz, "nz");
    if (m.dcz < m.q)
    {
        throw std::invalid_argument(
            "Number of complex values in z (nz / 2 + 1) is smaller than the number of localities per direction");
    }
    m.all_to_all = COMM_FLAG == "all_to_all";
    if (m.all_to_all && m.q < 3)
    {
        // below three sites HPX routes all_to_all through a root
        throw std::invalid_argument(
            "the 3D GPU pencil supports all_to_all only for at least three localities per direction (use p2p)");
    }
    m.pos_x = m.this_locality / m.q;
    m.pos_y = m.this_locality % m.q;
    m.z_offsets = hpxfft::util::block_offsets(m.dcz, m.q);
    m.zl = m.z_offsets[m.pos_y + 1] - m.z_offsets[m.pos_y];
    m.transposed_out_at_initialize = transposed_out_;
    // GPU resources of a previous initialize first
    m.fft_z = hpxfft::util::cufft_adapter::r2c_many();
    m.fft_y = hpxfft::util::cufft_adapter::c2c_many();
    m.fft_x = hpxfft::util::cufft_adapter::c2c_many();
    m.work_area = hpxfft::util::device_buffer<char>();
    m.d_in = hpxfft::util::device_buffer<double2>();
    m.d_a = hpxfft::util::device_buffer<double2>();
    m.d_b = hpxfft::util::device_buffer<double2>();
    m.ex_a.reset();
    m.ex_b.reset();
    m.device = hpxfft::util::select_device(device);
    m.set_device();
    m.stream = hpxfft::util::cuda_stream(true);
    m.ev.clear();
    for (int i = 0; i < 16; ++i)
    {
        m.ev.emplace_back(true);
    }
    if (!m.polling)
    {
        m.polling = hpxfft::util::cuda_polling::acquire();
    }
    hpx::chrono::high_resolution_timer timer;
    // the products in std::size_t, every value checked to fit the int of the plan API
    using hpxfft::util::cufft_adapter::plan_int;
    constexpr const char *what = "the 3D GPU pencil";
    const std::size_t xl = m.xl, yl = m.yl, ny = m.ny, nx = m.nx, dcz = m.dcz, zl = m.zl;
    // r2c in z-direction: all xl * yl rows, in place on the padded rows
    m.fft_z.plan(plan_int(m.nz_real, what),
                 plan_int(xl * yl, what),
                 1,
                 plan_int(2 * dcz, what),
                 1,
                 plan_int(dcz, what),
                 m.stream.get());
    // c2c in y-direction on the contiguous rows (x_local, z_local, y); c2c in x on the rows (y_local, z_local, x)
    m.fft_y.plan(plan_int(ny, what),
                 plan_int(xl * zl, what),
                 1,
                 plan_int(ny, what),
                 hpxfft::util::cufft_adapter::direction::forward,
                 m.stream.get());
    m.fft_x.plan(plan_int(nx, what),
                 plan_int(yl * zl, what),
                 1,
                 plan_int(nx, what),
                 hpxfft::util::cufft_adapter::direction::forward,
                 m.stream.get());
    const std::size_t work_bytes = std::max({ m.fft_z.work_size(), m.fft_y.work_size(), m.fft_x.work_size() });
    if (work_bytes > 0)
    {
        m.work_area = hpxfft::util::device_buffer<char>(work_bytes, m.stream.get());
        m.fft_z.set_work_area(m.work_area.data());
        m.fft_y.set_work_area(m.work_area.data());
        m.fft_x.set_work_area(m.work_area.data());
    }
    m.d_in = hpxfft::util::device_buffer<double2>(m.xl * m.yl * m.dcz, m.stream.get());
    m.d_a = hpxfft::util::device_buffer<double2>(m.xl * m.zl * m.ny, m.stream.get());
    m.d_b = hpxfft::util::device_buffer<double2>(m.yl * m.zl * m.nx, m.stream.get());
    HPXFFT_CUDA_CHECK(cudaStreamSynchronize(m.stream.get()));
    m.measurements["plan"] = timer.elapsed();
    m.measurements["plan_flops"] = m.fft_z.flops() + m.fft_y.flops() + m.fft_x.flops();
    // the two groups: A (same x position, varying y position, index pos_y) and B (same y position, index pos_x)
    // the sites of a group are not consecutive localities: group A holds the localities pos_x * q + j, group B j * q +
    // pos_y
    std::vector<std::size_t> localities_a, localities_b;
    for (std::size_t j = 0; j < m.q; ++j)
    {
        localities_a.push_back(m.pos_x * m.q + j);
        localities_b.push_back(j * m.q + m.pos_y);
    }
    m.ex_a.initialize(
        basename_prefix + "a/" + std::to_string(m.pos_x), m.q, m.pos_y, m.device, COMM_FLAG, std::move(localities_a));
    m.ex_b.initialize(
        basename_prefix + "b/" + std::to_string(m.pos_y), m.q, m.pos_x, m.device, COMM_FLAG, std::move(localities_b));
    m.barrier.reset();
    if (synchronize_after_upload_)
    {
        m.barrier.emplace(basename_prefix + "barrier");
    }
    m.ready = true;
    m.initialized = true;
}

hpxfft::fft3D::distributed::pencil_gpu::vector_3d hpxfft::fft3D::distributed::pencil_gpu::fft_3d_r2c()

try
{
    impl &m = *impl_;
    if (m.ready && m.transposed_out_at_initialize != transposed_out_)
    {
        throw std::logic_error("set_transposed_output must be called before initialize");
    }
    hpxfft::util::begin_transform(m.ready, "fft_3d_r2c of the 3D GPU pencil");
    namespace gpu = hpxfft::util::gpu;
    const std::size_t q = m.q, xl = m.xl, yl = m.yl, nx = m.nx, ny = m.ny, dcz = m.dcz, zl = m.zl;
    const std::size_t px = m.pos_x, py = m.pos_y;
    auto zcount = [&](std::size_t j) { return m.z_offsets[j + 1] - m.z_offsets[j]; };
    m.set_device();
    cudaStream_t s = m.stream.get();
    double2 *d_in = m.d_in.data(), *d_a = m.d_a.data(), *d_b = m.d_b.data();
    auto *z_in = reinterpret_cast<cufftDoubleComplex *>(d_in);
    auto *z_a = reinterpret_cast<cufftDoubleComplex *>(d_a);
    auto *z_b = reinterpret_cast<cufftDoubleComplex *>(d_b);
    auto &ev = m.ev;
    const bool transposed = m.transposed_out_at_initialize;
    const auto start_total = m.t.now();
    // The result (the input buffer itself unless the output is transposed) and the page-locking of the host buffers
    // for their copies, which then run asynchronously at the full bandwidth (see host_registration.hpp). Declared in
    // this order: the registrations end first, once the stream has finished with the buffers.
    vector_3d result;
    const hpxfft::util::host_registration pinned_input(m.host_values.data(), m.host_values.size() * sizeof(real), s);
    std::optional<hpxfft::util::host_registration> pinned_output;

    // ---- z transform
    ev[0].record(s);
    HPXFFT_CUDA_CHECK(
        cudaMemcpyAsync(d_in, m.host_values.data(), m.host_values.size() * sizeof(real), cudaMemcpyHostToDevice, s));
    ev[1].record(s);
    double sync_time = 0.0;
    if (m.barrier)
    {
        m.ex_a.stream_future(s).get();
        const auto sync_start = m.t.now();
        m.barrier->wait();
        sync_time = m.t.now() - sync_start;
        // a blocking wait may resume this HPX thread on another worker thread, whose current CUDA device
        // may be another one: the device again before the next allocation or launch
        m.set_device();
    }
    m.fft_z.execute(reinterpret_cast<double *>(d_in), z_in);
    ev[2].record(s);

    // ---- exchange A: z blocks out, y blocks in. Block j: (x_local, y_local, z block j)
    {
        std::vector<comm_row_t> rows(q);
        // the packing on s writes the rows: it must be done before they are freed (also by an exception)
        const hpxfft::util::stream_sync_guard rows_written(s);
        for (std::size_t j = 0; j < q; ++j)
        {
            if (j != py || m.all_to_all)
            {
                rows[j] = make_row(xl * yl * zcount(j));
                gpu::copy_block(d_in + m.z_offsets[j], dcz, as_double2(rows[j]), zcount(j), xl * yl, zcount(j), s);
            }
        }
        if (!m.all_to_all)
        {
            gpu::copy_box3d(d_in + m.z_offsets[py], yl * dcz, dcz, 1, d_a + py * yl, zl * ny, 1, ny, xl, yl, zl, s);
        }
        const auto start = m.t.now();
        m.ex_a.exchange(
            0,
            rows,
            m.ex_a.stream_future(s),
            [&](const std::size_t src, const double2 *block, cudaStream_t stream)
            { gpu::copy_box3d(block, yl * zl, zl, 1, d_a + src * yl, zl * ny, 1, ny, xl, yl, zl, stream); });
        m.measurements["first_comm"] = m.t.now() - start;
        m.set_device();
    }
    // ---- y transform
    ev[3].record(s);
    m.fft_y.execute(z_a, z_a);
    ev[4].record(s);

    // ---- exchange B: y blocks out, x blocks in. Block j: (x_local, z_local, y block j)
    {
        std::vector<comm_row_t> rows(q);
        // the packing on s writes the rows: it must be done before they are freed (also by an exception)
        const hpxfft::util::stream_sync_guard rows_written(s);
        for (std::size_t j = 0; j < q; ++j)
        {
            if (j != px || m.all_to_all)
            {
                rows[j] = make_row(xl * zl * yl);
                gpu::copy_block(d_a + j * yl, ny, as_double2(rows[j]), yl, xl * zl, yl, s);
            }
        }
        if (!m.all_to_all)
        {
            gpu::copy_box3d(d_a + px * yl, zl * ny, ny, 1, d_b + px * xl, 1, nx, zl * nx, xl, zl, yl, s);
        }
        const auto start = m.t.now();
        m.ex_b.exchange(
            0,
            rows,
            m.ex_b.stream_future(s),
            [&](const std::size_t src, const double2 *block, cudaStream_t stream)
            { gpu::copy_box3d(block, zl * yl, yl, 1, d_b + src * xl, 1, nx, zl * nx, xl, zl, yl, stream); });
        m.measurements["second_comm"] = m.t.now() - start;
        m.set_device();
    }
    // ---- x transform
    ev[5].record(s);
    m.fft_x.execute(z_b, z_b);
    ev[6].record(s);

    double third_comm = 0.0, fourth_comm = 0.0;
    if (transposed)
    {
        ev[7].record(s);
        result = vector_3d(yl, zl, 2 * nx, vector_3d::uninitialized);
        pinned_output.emplace(result.data(), result.size() * sizeof(real), s);
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(result.data(), d_b, result.size() * sizeof(real), cudaMemcpyDeviceToHost, s));
        ev[8].record(s);
        m.ex_b.stream_future(s).get();
    }
    else
    {
        // ---- exchange B back: x blocks out, y blocks in. Block j: (y_local, z_local, x block j)
        {
            std::vector<comm_row_t> rows(q);
            // the packing on s writes the rows: it must be done before they are freed (also by an exception)
            const hpxfft::util::stream_sync_guard rows_written(s);
            for (std::size_t j = 0; j < q; ++j)
            {
                if (j != px || m.all_to_all)
                {
                    rows[j] = make_row(yl * zl * xl);
                    gpu::copy_block(d_b + j * xl, nx, as_double2(rows[j]), xl, yl * zl, xl, s);
                }
            }
            if (!m.all_to_all)
            {
                gpu::copy_box3d(d_b + px * xl, zl * nx, nx, 1, d_a + px * yl, 1, ny, zl * ny, yl, zl, xl, s);
            }
            const auto start = m.t.now();
            m.ex_b.exchange(
                1,
                rows,
                m.ex_b.stream_future(s),
                [&](const std::size_t src, const double2 *block, cudaStream_t stream)
                { gpu::copy_box3d(block, zl * xl, xl, 1, d_a + src * yl, 1, ny, zl * ny, yl, zl, xl, stream); });
            third_comm = m.t.now() - start;
            m.set_device();
        }
        // ---- exchange A back: y blocks out, z blocks in. Block j: (x_local, z_local, y block j)
        {
            std::vector<comm_row_t> rows(q);
            // the packing on s writes the rows: it must be done before they are freed (also by an exception)
            const hpxfft::util::stream_sync_guard rows_written(s);
            for (std::size_t j = 0; j < q; ++j)
            {
                if (j != py || m.all_to_all)
                {
                    rows[j] = make_row(xl * zl * yl);
                    gpu::copy_block(d_a + j * yl, ny, as_double2(rows[j]), yl, xl * zl, yl, s);
                }
            }
            if (!m.all_to_all)
            {
                gpu::copy_box3d(d_a + py * yl, zl * ny, ny, 1, d_in + m.z_offsets[py], yl * dcz, 1, dcz, xl, zl, yl, s);
            }
            const auto start = m.t.now();
            m.ex_a.exchange(
                1,
                rows,
                m.ex_a.stream_future(s),
                [&](const std::size_t src, const double2 *block, cudaStream_t stream)
                {
                    const std::size_t zs = zcount(src);
                    gpu::copy_box3d(
                        block, zs * yl, yl, 1, d_in + m.z_offsets[src], yl * dcz, 1, dcz, xl, zs, yl, stream);
                });
            fourth_comm = m.t.now() - start;
            m.set_device();
        }
        ev[7].record(s);
        // the input buffer (same shape, no longer needed, page-locked) takes the result: its pages are mapped
        // already, a new buffer would be faulted in page by page by the copy
        result = std::move(m.host_values);
        HPXFFT_CUDA_CHECK(
            cudaMemcpyAsync(result.data(), d_in, result.size() * sizeof(real), cudaMemcpyDeviceToHost, s));
        ev[8].record(s);
        m.ex_a.stream_future(s).get();
    }
    const auto stop_total = m.t.now();
    using cev = hpxfft::util::cuda_event;
    m.measurements["h2d"] = cev::elapsed(ev[0], ev[1]);
    m.measurements["first_fftw"] = cev::elapsed(ev[1], ev[2]);
    m.measurements["second_fftw"] = cev::elapsed(ev[3], ev[4]);
    m.measurements["third_fftw"] = cev::elapsed(ev[5], ev[6]);
    m.measurements["third_comm"] = third_comm;
    m.measurements["fourth_comm"] = fourth_comm;
    m.measurements["d2h"] = cev::elapsed(ev[7], ev[8]);
    m.measurements["total"] = stop_total - start_total;
    m.measurements["sync"] = sync_time;
    // every row sent to this locality was received: no slot of the mailbox is left
    m.ex_a.finish();
    m.ex_b.finish();
    return result;
}
catch (...)
{
    // a failure on this locality (in the exchange or anywhere else in the transform): the peers of the mailbox
    // exchange would wait for its rows
    impl_->ex_a.fail();
    impl_->ex_b.fail();
    throw;
}

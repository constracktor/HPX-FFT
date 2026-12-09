#include "../../../include/hpxfft/3D/distributed/loop_gpu.hpp"
#include "../../../include/hpxfft/util/adapter_cufft.hpp"
#include "../../../include/hpxfft/util/blocks.hpp"
#include "../../../include/hpxfft/util/check_shape.hpp"
#include "../../../include/hpxfft/util/comm_basename.hpp"
#include "../../../include/hpxfft/util/comm_flag.hpp"
#include "../../../include/hpxfft/util/cuda_polling.hpp"
#include "../../../include/hpxfft/util/cuda_stream.hpp"
#include "../../../include/hpxfft/util/device_api.hpp"
#include "../../../include/hpxfft/util/device_buffer.hpp"
#include "../../../include/hpxfft/util/device_exchange.hpp"
#include "../../../include/hpxfft/util/gpu_kernels.hpp"
#include "../../../include/hpxfft/util/host_registration.hpp"
#include "../../../include/hpxfft/util/measurement.hpp"
#include "../../../include/hpxfft/util/real_length.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <hpx/hpx_init.hpp>
#include <hpx/timing/high_resolution_timer.hpp>
#include <optional>
#include <stdexcept>

using hpxfft::util::as_double2;
using hpxfft::util::comm_row_t;
using hpxfft::util::make_row;

// Layout of a transform (x, y, z are the global dimensions, xl, yl the local blocks, zl the z block of this locality,
// zo the z offsets; pos_x, pos_y the position in the q x q grid; the buffer: the caller's, or the internal one of the
// host API):
//   buffer  (xl, yl, dcz)  input; z transform (padded r2c in place)
//   exchange A within the group of the same pos_x (index pos_y): z blocks out, y blocks in
//   scratch (xl, zl, ny)   y transform (contiguous)
//   exchange B within the group of the same pos_y (index pos_x): y blocks out, x blocks in
//   buffer  (yl, zl, nx)   x transform (contiguous); the transposed output. The input in the buffer is consumed once
//                          exchange A has returned (it waits for its packing on the stream before it sends). With
//                          uneven z blocks this block is larger than the input on the first localities of a group:
//                          the buffer has room for the larger of the two, also for the natural output.
//   exchange B back to the scratch, exchange A back to the buffer (natural output)
struct hpxfft::fft3D::distributed::pencil_gpu::impl
{
    std::size_t xl = 0, yl = 0, nx = 0, ny = 0, dcz = 0, nz_real = 0, zl = 0;
    std::size_t q = 0, pos_x = 0, pos_y = 0;
    std::vector<std::size_t> z_offsets;
    std::size_t this_locality = 0;
    int device = 0;
    bool all_to_all = false;
    bool ready = false;        // host API: the data of initialize is here, one fft_3d_r2c allowed
    bool initialized = false;  // shape, plans, scratch and exchanges are set up
    bool broken = false;       // a transform failed: initialize again
    std::atomic<bool> busy{ false };  // a transform of this object runs
    bool transposed_out_at_initialize = false;
    // GPU resources. Order matters: the stream outlives what was enqueued on it, the buffers and plans the stream.
    hpxfft::util::cuda_stream stream;
    hpxfft::util::cufft_adapter::r2c_many fft_z;
    hpxfft::util::cufft_adapter::c2c_many fft_y, fft_x;
    hpxfft::util::device_buffer<char> work_area;
    hpxfft::util::device_buffer<double2> d_values;  // host API only: the data (the larger of input and output)
    hpxfft::util::device_buffer<double2> scratch;   // xl x zl x ny complex
    vector_3d host_values;
    std::vector<hpxfft::util::cuda_event> ev;
    // end of the last transform on its stream: the next one (maybe on another stream) and the release of the scratch
    // buffer, plans and work area wait for it
    hpxfft::util::cuda_event ev_done;
    std::map<std::string, real> measurements;
    hpxfft::util::cuda_polling polling;
    std::optional<hpx::distributed::barrier> barrier;  // after the upload, see set_synchronize_after_upload
    hpxfft::util::device_exchange ex_a, ex_b;
    hpx::chrono::high_resolution_timer t = hpx::chrono::high_resolution_timer();

    ~impl() { wait_done(); }

    void set_device() const { HPXFFT_CUDA_CHECK(cudaSetDevice(device)); }

    // blocks until the last transform has left the GPU (its tail may run on a stream of the caller)
    void wait_done() noexcept
    {
        if (ev_done)
        {
            cudaEventSynchronize(ev_done.get());
        }
    }

    // complex values of the input block and of the x pencils (the transposed output)
    std::size_t input_count() const { return xl * yl * dcz; }

    std::size_t x_pencil_count() const { return yl * zl * nx; }

    // the buffer holds the input, the x pencils (with either output: the x transform runs there) and the output; with
    // uneven z blocks the x pencils are larger than the input on the first localities of a group
    std::size_t buffer_count() const { return std::max(input_count(), x_pencil_count()); }

    void setup(std::size_t x_local,
               std::size_t y_local,
               std::size_t c_z,
               std::size_t r_z,
               const std::string &COMM_FLAG,
               const std::string &basename_prefix,
               int requested_device,
               bool host_buffer,
               bool synchronize_after_upload);

    // host wall time of the four exchanges (0 if skipped)
    struct comm_times
    {
        double first = 0.0, second = 0.0, third = 0.0, fourth = 0.0;
    };

    comm_times run(double2 *buf, cudaStream_t s, bool transposed);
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

hpxfft::util::local_layout hpxfft::fft3D::distributed::pencil_gpu::layout() const
{
    const impl &m = *impl_;
    hpxfft::util::require_initialized(m.initialized, "layout of the 3D GPU pencil");
    hpxfft::util::local_layout l;
    l.in_n0 = m.xl;
    l.in_n1 = m.yl;
    l.in_rows = m.xl * m.yl;
    l.in_row_len = 2 * m.dcz;
    l.in_offset = m.pos_x * m.xl;
    l.in_offset1 = m.pos_y * m.yl;
    l.transposed = transposed_out_;
    if (transposed_out_)
    {
        l.out_n0 = m.yl;
        l.out_n1 = m.zl;
        l.out_n2 = m.nx;
        l.out_offset = m.pos_x * m.yl;
        l.out_offset1 = m.z_offsets[m.pos_y];
    }
    else
    {
        l.out_n0 = m.xl;
        l.out_n1 = m.yl;
        l.out_n2 = m.dcz;
        l.out_offset = l.in_offset;
        l.out_offset1 = l.in_offset1;
    }
    l.buffer_doubles = 2 * m.buffer_count();
    return l;
}

hpxfft::real hpxfft::fft3D::distributed::pencil_gpu::get_measurement(const std::string &name) const
{
    return hpxfft::util::get_measurement(impl_->measurements, name);
}

// Shape, plans, scratch (and with host_buffer the device buffer of the host API) and the two exchanges. Collective.
void hpxfft::fft3D::distributed::pencil_gpu::impl::setup(const std::size_t x_local,
                                                           const std::size_t y_local,
                                                           const std::size_t c_z,
                                                           const std::size_t r_z,
                                                           const std::string &COMM_FLAG,
                                                           const std::string &basename_prefix,
                                                           const int requested_device,
                                                           const bool host_buffer,
                                                           const bool synchronize_after_upload)
{
    impl &m = *this;
    m.this_locality = hpx::get_locality_id();
    const std::size_t num_localities = hpx::get_num_localities(hpx::launch::sync);
    m.q = static_cast<std::size_t>(std::sqrt(static_cast<double>(num_localities)) + 0.5);
    if (m.q * m.q != num_localities)
    {
        throw std::invalid_argument("Number of localities must be a square number using pencil decomposition");
    }
    m.xl = x_local;
    m.yl = y_local;
    m.nx = m.xl * m.q;
    m.ny = m.yl * m.q;
    m.dcz = c_z;
    m.nz_real = r_z;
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
    // GPU resources of a previous initialize first, once its last transform has left the GPU
    m.wait_done();
    m.fft_z = hpxfft::util::cufft_adapter::r2c_many();
    m.fft_y = hpxfft::util::cufft_adapter::c2c_many();
    m.fft_x = hpxfft::util::cufft_adapter::c2c_many();
    m.work_area = hpxfft::util::device_buffer<char>();
    m.d_values = hpxfft::util::device_buffer<double2>();
    m.scratch = hpxfft::util::device_buffer<double2>();
    m.ex_a.reset();
    m.ex_b.reset();
    m.device = hpxfft::util::select_device(requested_device);
    m.set_device();
    m.stream = hpxfft::util::cuda_stream(true);
    m.ev.clear();
    for (int i = 0; i < 16; ++i)
    {
        m.ev.emplace_back(true);
    }
    m.ev_done = hpxfft::util::cuda_event(true);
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
    if (host_buffer)
    {
        m.d_values = hpxfft::util::device_buffer<double2>(m.buffer_count(), m.stream.get());
    }
    m.scratch = hpxfft::util::device_buffer<double2>(xl * zl * ny, m.stream.get());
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
    if (synchronize_after_upload)
    {
        m.barrier.emplace(basename_prefix + "barrier");
    }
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
    const std::size_t num_localities = hpx::get_num_localities(hpx::launch::sync);
    const std::size_t q = static_cast<std::size_t>(std::sqrt(static_cast<double>(num_localities)) + 0.5);
    if (q * q != num_localities)
    {
        // before the check of the row length, as before the device-resident API
        throw std::invalid_argument("Number of localities must be a square number using pencil decomposition");
    }
    if (m.host_values.n_z() % 2 != 0)
    {
        throw std::invalid_argument("the row length of the data (2 * (nz / 2 + 1) values) must be even");
    }
    const std::size_t c_z = m.host_values.n_z() / 2;
    m.transposed_out_at_initialize = transposed_out_;
    m.setup(m.host_values.n_x(),
            m.host_values.n_y(),
            c_z,
            hpxfft::util::real_length(c_z, nz, "nz"),
            COMM_FLAG,
            basename_prefix,
            device,
            true,
            synchronize_after_upload_);
    m.broken = false;
    m.ready = true;
    m.initialized = true;
}

void hpxfft::fft3D::distributed::pencil_gpu::initialize(const std::size_t nx,
                                                        const std::size_t ny,
                                                        const std::size_t nz,
                                                        const std::string COMM_FLAG,
                                                        const std::string /*PLAN_FLAG*/,
                                                        const int device)
{
    impl &m = *impl_;
    m.ready = false;
    m.initialized = false;
    hpxfft::util::check_comm_flag(COMM_FLAG, { "p2p", "all_to_all", "mailbox" }, "the 3D GPU pencil");
    const std::string basename_prefix = hpxfft::util::unique_basename_prefix("hpxfft/pencil_gpu/");
    // no data of the host API
    m.host_values = vector_3d();
    hpxfft::util::check_equal_local_shape({ nx, ny, nz });
    const std::size_t num_localities = hpx::get_num_localities(hpx::launch::sync);
    const std::size_t q = static_cast<std::size_t>(std::sqrt(static_cast<double>(num_localities)) + 0.5);
    if (q * q != num_localities)
    {
        throw std::invalid_argument("Number of localities must be a square number using pencil decomposition");
    }
    if (nx == 0 || ny == 0 || nz == 0 || nx % q != 0 || ny % q != 0)
    {
        throw std::invalid_argument("the 3D GPU pencil needs nx, ny and nz > 0 and nx and ny divisible by the number "
                                    "of localities per direction");
    }
    m.setup(nx / q, ny / q, nz / 2 + 1, nz, COMM_FLAG, basename_prefix, device, false, false);
    m.broken = false;
    m.initialized = true;
}

// The transform on the device: the input block in `buf` (xl x yl padded rows), the result there too; everything on
// `s` (and the receive streams of the exchanges, whose work is done when they return). The plans are bound to `s`.
// Returns when all work is queued (suspends in the exchanges); ev_done marks the end on `s`.
hpxfft::fft3D::distributed::pencil_gpu::impl::comm_times
hpxfft::fft3D::distributed::pencil_gpu::impl::run(double2 *const buf, cudaStream_t s, const bool transposed)
{
    namespace gpu = hpxfft::util::gpu;
    impl &m = *this;
    const std::size_t q = m.q, xl = m.xl, yl = m.yl, nx = m.nx, ny = m.ny, dcz = m.dcz, zl = m.zl;
    const std::size_t px = m.pos_x, py = m.pos_y;
    auto zcount = [&m](std::size_t j) { return m.z_offsets[j + 1] - m.z_offsets[j]; };
    // d_in: the input and the natural output, d_b: the x pencils (the transposed output), both in the buffer; d_a:
    // the y pencils in the scratch buffer
    double2 *const d_in = buf, *const d_b = buf, *const d_a = m.scratch.data();
    auto *z_in = reinterpret_cast<cufftDoubleComplex *>(d_in);
    auto *z_a = reinterpret_cast<cufftDoubleComplex *>(d_a);
    auto *z_b = reinterpret_cast<cufftDoubleComplex *>(d_b);
    auto &ev = m.ev;
    comm_times times;
    // every transform is a new epoch on both exchanges (each counts its own transforms)
    m.ex_a.begin();
    m.ex_b.begin();
    // the tail of the previous transform (on its stream, maybe another one) may still read the scratch buffer, which
    // the packing and the unpacking write
    HPXFFT_CUDA_CHECK(cudaStreamWaitEvent(s, m.ev_done.get(), 0));
    m.ex_a.streams_wait(m.ev_done.get());
    m.ex_b.streams_wait(m.ev_done.get());
    m.fft_z.set_stream(s);
    m.fft_y.set_stream(s);
    m.fft_x.set_stream(s);

    // ---- z transform
    m.fft_z.execute(reinterpret_cast<double *>(d_in), z_in);
    ev[2].record(s);

    // ---- exchange A: z blocks out, y blocks in. Block j: (x_local, y_local, z block j)
    {
        std::vector<comm_row_t> rows(q);
        // the packing on s writes the rows: it must be done before they are freed (also by an exception); work queued
        // on s after the pack (by the caller too) is not waited for
        hpxfft::util::event_sync_guard rows_written(s);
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
        rows_written.mark();
        const auto start = m.t.now();
        // returns once the packing above is done (the rows are sent after it): the input in the buffer is consumed
        m.ex_a.exchange(
            0,
            rows,
            m.ex_a.stream_future(s),
            [d_a, xl, yl, zl, ny](const std::size_t src, const double2 *block, cudaStream_t stream)
            { gpu::copy_box3d(block, yl * zl, zl, 1, d_a + src * yl, zl * ny, 1, ny, xl, yl, zl, stream); });
        times.first = m.t.now() - start;
        // the wait may resume this HPX thread on a worker thread with another current device
        m.set_device();
    }
    // ---- y transform
    ev[3].record(s);
    m.fft_y.execute(z_a, z_a);
    ev[4].record(s);

    // ---- exchange B: y blocks out, x blocks in (to the buffer). Block j: (x_local, z_local, y block j)
    {
        std::vector<comm_row_t> rows(q);
        hpxfft::util::event_sync_guard rows_written(s);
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
        rows_written.mark();
        const auto start = m.t.now();
        m.ex_b.exchange(
            0,
            rows,
            m.ex_b.stream_future(s),
            [d_b, xl, yl, zl, nx](const std::size_t src, const double2 *block, cudaStream_t stream)
            { gpu::copy_box3d(block, zl * yl, yl, 1, d_b + src * xl, 1, nx, zl * nx, xl, zl, yl, stream); });
        times.second = m.t.now() - start;
        m.set_device();
    }
    // ---- x transform
    ev[5].record(s);
    m.fft_x.execute(z_b, z_b);
    ev[6].record(s);

    if (!transposed)
    {
        // ---- exchange B back: x blocks out, y blocks in. Block j: (y_local, z_local, x block j)
        {
            std::vector<comm_row_t> rows(q);
            hpxfft::util::event_sync_guard rows_written(s);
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
            rows_written.mark();
            const auto start = m.t.now();
            // returns once the packing above is done: the x pencils in the buffer are consumed
            m.ex_b.exchange(
                1,
                rows,
                m.ex_b.stream_future(s),
                [d_a, xl, yl, zl, ny](const std::size_t src, const double2 *block, cudaStream_t stream)
                { gpu::copy_box3d(block, zl * xl, xl, 1, d_a + src * yl, 1, ny, zl * ny, yl, zl, xl, stream); });
            times.third = m.t.now() - start;
            m.set_device();
        }
        // ---- exchange A back: y blocks out, z blocks in (to the buffer). Block j: (x_local, z_local, y block j)
        {
            std::vector<comm_row_t> rows(q);
            hpxfft::util::event_sync_guard rows_written(s);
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
            rows_written.mark();
            const auto start = m.t.now();
            m.ex_a.exchange(1,
                            rows,
                            m.ex_a.stream_future(s),
                            [&m, d_in, xl, yl, dcz, zcount](const std::size_t src, const double2 *block,
                                                            cudaStream_t stream)
                            {
                                const std::size_t zs = zcount(src);
                                gpu::copy_box3d(block,
                                                zs * yl,
                                                yl,
                                                1,
                                                d_in + m.z_offsets[src],
                                                yl * dcz,
                                                1,
                                                dcz,
                                                xl,
                                                zs,
                                                yl,
                                                stream);
                            });
            times.fourth = m.t.now() - start;
            m.set_device();
        }
    }
    // the unpacking on the receive streams is done (the exchanges waited for it): the rest is on s
    m.ev_done.record(s);
    // every row sent to this locality was received: no slot of the mailboxes is left
    m.ex_a.finish();
    m.ex_b.finish();
    return times;
}

hpxfft::fft3D::distributed::pencil_gpu::vector_3d hpxfft::fft3D::distributed::pencil_gpu::fft_3d_r2c()
{
    impl &m = *impl_;
    // rejections of the call itself leave the object (and a transform that runs) alone
    const hpxfft::util::busy_guard busy(m.busy, "fft_3d_r2c of the 3D GPU pencil");
    if (m.ready && m.transposed_out_at_initialize != transposed_out_)
    {
        throw std::logic_error("set_transposed_output must be called before initialize");
    }
    hpxfft::util::begin_transform(m.ready, "fft_3d_r2c of the 3D GPU pencil");
    try
    {
        return host_transform();
    }
    catch (...)
    {
        // a failure on this locality (in the exchanges or anywhere else in the transform): the peers of the mailbox
        // exchanges would wait for its rows
        m.ex_a.fail();
        m.ex_b.fail();
        m.broken = true;
        throw;
    }
}

// upload, run, download
hpxfft::fft3D::distributed::pencil_gpu::vector_3d hpxfft::fft3D::distributed::pencil_gpu::host_transform()
{
    impl &m = *impl_;
    const bool transposed = m.transposed_out_at_initialize;
    m.set_device();
    cudaStream_t s = m.stream.get();
    double2 *const buf = m.d_values.data();
    auto &ev = m.ev;
    const auto start_total = m.t.now();
    // The result (the input buffer itself unless the output is transposed) and the page-locking of the host buffers
    // for their copies, which then run asynchronously at the full bandwidth (see host_registration.hpp). Declared in
    // this order: the registrations end first, once the stream has finished with the buffers.
    vector_3d result;
    const hpxfft::util::host_registration pinned_input(m.host_values.data(), m.host_values.size() * sizeof(real), s);
    std::optional<hpxfft::util::host_registration> pinned_output;

    // ---- upload
    ev[0].record(s);
    HPXFFT_CUDA_CHECK(
        cudaMemcpyAsync(buf, m.host_values.data(), m.host_values.size() * sizeof(real), cudaMemcpyHostToDevice, s));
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

    // ---- the transform on the device
    const impl::comm_times comm = m.run(buf, s, transposed);

    // ---- download
    ev[7].record(s);
    if (transposed)
    {
        result = vector_3d(m.yl, m.zl, 2 * m.nx, vector_3d::uninitialized);
        pinned_output.emplace(result.data(), result.size() * sizeof(real), s);
    }
    else
    {
        // the input buffer (same shape, no longer needed, page-locked) takes the result: its pages are mapped
        // already, a new buffer would be faulted in page by page by the copy
        result = std::move(m.host_values);
    }
    HPXFFT_CUDA_CHECK(cudaMemcpyAsync(result.data(), buf, result.size() * sizeof(real), cudaMemcpyDeviceToHost, s));
    ev[8].record(s);
    m.ex_a.stream_future(s).get();
    const auto stop_total = m.t.now();
    using cev = hpxfft::util::cuda_event;
    m.measurements["h2d"] = cev::elapsed(ev[0], ev[1]);
    m.measurements["first_fftw"] = cev::elapsed(ev[1], ev[2]);
    m.measurements["first_comm"] = comm.first;
    m.measurements["second_fftw"] = cev::elapsed(ev[3], ev[4]);
    m.measurements["second_comm"] = comm.second;
    m.measurements["third_fftw"] = cev::elapsed(ev[5], ev[6]);
    m.measurements["third_comm"] = comm.third;
    m.measurements["fourth_comm"] = comm.fourth;
    m.measurements["d2h"] = cev::elapsed(ev[7], ev[8]);
    m.measurements["total"] = stop_total - start_total;
    m.measurements["sync"] = sync_time;
    return result;
}

hpx::future<void> hpxfft::fft3D::distributed::pencil_gpu::fft_3d_r2c_device(
    double *const data, const std::size_t capacity_doubles, CUstream_st *const stream)
{
    impl &m = *impl_;
    const std::string what = "fft_3d_r2c_device of the 3D GPU pencil";
    hpxfft::util::check_device_state(m.initialized, m.broken, what);
    const hpxfft::util::busy_guard busy(m.busy, what);
    // the device is current while this call works; it is set again after every suspension (see run)
    const hpxfft::util::device_guard device(m.device);
    // the arguments are checked before any communication (pass the same kind of buffer on every locality: peers of
    // a locality that rejects its arguments wait in their exchange)
    cudaStream_t s = hpxfft::util::check_device_arguments(
        data, capacity_doubles, layout().buffer_doubles, m.device, stream, m.stream.get(), what);
    try
    {
        m.run(reinterpret_cast<double2 *>(data), s, transposed_out_);
        // the future keeps the polling of the CUDA events alive, also if the object is destroyed before it is ready
        auto keep = std::make_shared<hpxfft::util::cuda_polling>(hpxfft::util::cuda_polling::acquire());
        return m.ex_a.stream_future(s).then([keep](hpx::future<void> &&done) { done.get(); });
    }
    catch (...)
    {
        // as in fft_3d_r2c: the peers of the mailbox exchanges (both groups) learn about the failure
        m.ex_a.fail();
        m.ex_b.fail();
        m.broken = true;
        throw;
    }
}

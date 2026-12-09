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
#include <hpx/hpx_init.hpp>
#include <hpx/timing/high_resolution_timer.hpp>
#include <optional>
#include <stdexcept>

using hpxfft::util::as_double2;
using hpxfft::util::comm_row_t;
using hpxfft::util::make_row;

// Layout of a transform (the buffer: the caller's, or the internal one of the host API):
//   buffer  (x_local, y, dcz)  input; z transform (padded r2c in place), y transform (strided, per x plane)
//   exchange: y blocks out, x blocks in
//   scratch (y_local, dcz, x)  x transform (contiguous); transposed output: out of place into the buffer
//   exchange back to the buffer (natural output)
struct hpxfft::fft3D::distributed::slab_gpu::impl
{
    // parameters
    std::size_t n_x_local = 0, n_y_local = 0;
    std::size_t dim_r_z = 0, dim_c_z = 0, dim_c_y = 0, dim_c_x = 0;
    std::vector<std::size_t> y_offsets;
    std::size_t this_locality = 0, num_localities = 0;
    int device = 0;
    bool all_to_all = false;
    bool ready = false;        // host API: the data of initialize is here, one fft_3d_r2c allowed
    bool initialized = false;  // shape, plans, scratch and exchange are set up
    bool broken = false;       // a transform failed: initialize again
    std::atomic<bool> busy{ false };  // a transform of this object runs
    bool transposed_out_at_initialize = false;
    // GPU resources. Order matters: the stream outlives what was enqueued on it, the buffers and plans the stream.
    hpxfft::util::cuda_stream stream;
    hpxfft::util::cufft_adapter::r2c_many fft_z;
    hpxfft::util::cufft_adapter::c2c_many fft_y, fft_x;
    hpxfft::util::device_buffer<char> work_area;
    hpxfft::util::device_buffer<double2> d_values;  // host API only: the data (the larger of input and output)
    hpxfft::util::device_buffer<double2> scratch;   // n_y_local x dim_c_z x nx complex: the exchanged data
    vector_3d host_values;
    hpxfft::util::cuda_event ev_start, ev_h2d, ev_z, ev_y, ev_pack1, ev_pre_x, ev_x, ev_pack2, ev_pre_d2h, ev_d2h;
    // end of the last transform on its stream: the next one (maybe on another stream) and the release of the scratch
    // buffer, plans and work area wait for it
    hpxfft::util::cuda_event ev_done;
    std::map<std::string, real> measurements;
    hpxfft::util::cuda_polling polling;
    std::optional<hpx::distributed::barrier> barrier;  // after the upload, see set_synchronize_after_upload
    hpxfft::util::device_exchange ex;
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

    // complex values of the input block and of the output block
    std::size_t input_count() const { return n_x_local * dim_c_y * dim_c_z; }

    std::size_t output_count(const bool transposed) const
    {
        return transposed ? n_y_local * dim_c_z * dim_c_x : input_count();
    }

    void setup(std::size_t nx_local,
               std::size_t c_y,
               std::size_t c_z,
               std::size_t r_z,
               const std::string &COMM_FLAG,
               const std::string &basename_prefix,
               int requested_device,
               bool host_buffer,
               bool transposed,
               bool synchronize_after_upload);

    // host wall time of the two exchanges (0 if skipped)
    struct comm_times
    {
        double first = 0.0, second = 0.0;
    };

    comm_times run(double2 *buf, cudaStream_t s, bool transposed);
};

hpxfft::fft3D::distributed::slab_gpu::slab_gpu() :
    impl_(std::make_unique<impl>())
{ }

hpxfft::fft3D::distributed::slab_gpu::~slab_gpu() = default;
hpxfft::fft3D::distributed::slab_gpu::slab_gpu(slab_gpu &&) noexcept = default;
hpxfft::fft3D::distributed::slab_gpu &hpxfft::fft3D::distributed::slab_gpu::operator=(slab_gpu &&) noexcept = default;

std::size_t hpxfft::fft3D::distributed::slab_gpu::local_y_count() const
{
    hpxfft::util::require_initialized(impl_->initialized, "local_y_count of the 3D GPU slab");
    return impl_->n_y_local;
}

std::size_t hpxfft::fft3D::distributed::slab_gpu::local_y_offset() const
{
    hpxfft::util::require_initialized(impl_->initialized, "local_y_offset of the 3D GPU slab");
    return impl_->y_offsets[impl_->this_locality];
}

hpxfft::util::local_layout hpxfft::fft3D::distributed::slab_gpu::layout() const
{
    const impl &m = *impl_;
    hpxfft::util::require_initialized(m.initialized, "layout of the 3D GPU slab");
    hpxfft::util::local_layout l;
    l.in_n0 = m.n_x_local;
    l.in_n1 = m.dim_c_y;
    l.in_rows = m.n_x_local * m.dim_c_y;
    l.in_row_len = 2 * m.dim_c_z;
    l.in_offset = m.this_locality * m.n_x_local;
    l.in_offset1 = 0;
    l.transposed = transposed_out_;
    if (transposed_out_)
    {
        l.out_n0 = m.n_y_local;
        l.out_n1 = m.dim_c_z;
        l.out_n2 = m.dim_c_x;
        l.out_offset = m.y_offsets[m.this_locality];
    }
    else
    {
        l.out_n0 = m.n_x_local;
        l.out_n1 = m.dim_c_y;
        l.out_n2 = m.dim_c_z;
        l.out_offset = l.in_offset;
    }
    l.buffer_doubles = 2 * std::max(m.input_count(), m.output_count(transposed_out_));
    return l;
}

hpxfft::real hpxfft::fft3D::distributed::slab_gpu::get_measurement(const std::string &name) const
{
    return hpxfft::util::get_measurement(impl_->measurements, name);
}

// Shape, plans, scratch (and with host_buffer the device buffer of the host API for the output `transposed`) and
// exchange. Collective.
void hpxfft::fft3D::distributed::slab_gpu::impl::setup(const std::size_t nx_local,
                                                         const std::size_t c_y,
                                                         const std::size_t c_z,
                                                         const std::size_t r_z,
                                                         const std::string &COMM_FLAG,
                                                         const std::string &basename_prefix,
                                                         const int requested_device,
                                                         const bool host_buffer,
                                                         const bool transposed,
                                                         const bool synchronize_after_upload)
{
    impl &m = *this;
    m.this_locality = hpx::get_locality_id();
    m.num_localities = hpx::get_num_localities(hpx::launch::sync);
    m.n_x_local = nx_local;
    m.dim_c_x = m.n_x_local * m.num_localities;
    m.dim_c_y = c_y;
    m.dim_c_z = c_z;
    m.dim_r_z = r_z;
    if (m.dim_c_y < m.num_localities)
    {
        throw std::invalid_argument("Dimension y of the 3D Matrix is smaller than the number of localities");
    }
    m.all_to_all = COMM_FLAG == "all_to_all";
    if (m.all_to_all && m.num_localities < 3)
    {
        // below three sites HPX routes all_to_all through a root: every row would pass through one GPU
        throw std::invalid_argument("the 3D GPU slab supports all_to_all only for at least three localities (use p2p)");
    }
    m.y_offsets = hpxfft::util::block_offsets(m.dim_c_y, m.num_localities);
    m.n_y_local = m.y_offsets[m.this_locality + 1] - m.y_offsets[m.this_locality];
    // GPU resources of a previous initialize first, once its last transform has left the GPU
    m.wait_done();
    m.fft_z = hpxfft::util::cufft_adapter::r2c_many();
    m.fft_y = hpxfft::util::cufft_adapter::c2c_many();
    m.fft_x = hpxfft::util::cufft_adapter::c2c_many();
    m.work_area = hpxfft::util::device_buffer<char>();
    m.d_values = hpxfft::util::device_buffer<double2>();
    m.scratch = hpxfft::util::device_buffer<double2>();
    m.ex.reset();
    m.device = hpxfft::util::select_device(requested_device);
    m.set_device();
    m.stream = hpxfft::util::cuda_stream(true);
    for (auto *e :
         { &m.ev_start,
           &m.ev_h2d,
           &m.ev_z,
           &m.ev_y,
           &m.ev_pack1,
           &m.ev_pre_x,
           &m.ev_x,
           &m.ev_pack2,
           &m.ev_pre_d2h,
           &m.ev_d2h,
           &m.ev_done })
    {
        *e = hpxfft::util::cuda_event(true);
    }
    if (!m.polling)
    {
        m.polling = hpxfft::util::cuda_polling::acquire();
    }
    hpx::chrono::high_resolution_timer timer;
    // the products in std::size_t, every value checked to fit the int of the plan API
    using hpxfft::util::cufft_adapter::plan_int;
    constexpr const char *what = "the 3D GPU slab";
    const std::size_t xl = m.n_x_local, ny = m.dim_c_y, dcz = m.dim_c_z, nx = m.dim_c_x, nyl = m.n_y_local;
    // r2c in z-direction: all xl * ny rows at once, in place on the padded rows
    m.fft_z.plan(plan_int(m.dim_r_z, what),
                 plan_int(xl * ny, what),
                 1,
                 plan_int(2 * dcz, what),
                 1,
                 plan_int(dcz, what),
                 m.stream.get());
    // c2c in y-direction: the dcz columns of one x plane (stride dcz); executed once per local x plane
    m.fft_y.plan(plan_int(ny, what),
                 plan_int(dcz, what),
                 plan_int(dcz, what),
                 1,
                 hpxfft::util::cufft_adapter::direction::forward,
                 m.stream.get());
    // c2c in x-direction on the contiguous rows of the exchanged layout (y_local, z, x) (in place, or out of place
    // into the buffer for the transposed output)
    m.fft_x.plan(plan_int(nx, what),
                 plan_int(nyl * dcz, what),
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
        m.d_values =
            hpxfft::util::device_buffer<double2>(std::max(m.input_count(), m.output_count(transposed)), m.stream.get());
    }
    m.scratch = hpxfft::util::device_buffer<double2>(nyl * dcz * nx, m.stream.get());
    HPXFFT_CUDA_CHECK(cudaStreamSynchronize(m.stream.get()));
    m.measurements["plan"] = timer.elapsed();
    m.measurements["plan_flops"] = m.fft_z.flops() + m.n_x_local * m.fft_y.flops() + m.fft_x.flops();
    m.ex.initialize(basename_prefix + "0", m.num_localities, m.this_locality, m.device, COMM_FLAG);
    m.barrier.reset();
    if (synchronize_after_upload)
    {
        m.barrier.emplace(basename_prefix + "barrier");
    }
}

void hpxfft::fft3D::distributed::slab_gpu::initialize(
    vector_3d values_vec,
    const std::string COMM_FLAG,
    const std::string /*PLAN_FLAG*/,
    const std::size_t nz,
    const int device)
{
    impl &m = *impl_;
    m.ready = false;
    m.initialized = false;
    // reject an unsupported run flag before any collective operation (the flag is the same on all localities)
    hpxfft::util::check_comm_flag(COMM_FLAG, { "p2p", "all_to_all", "mailbox" }, "the 3D GPU slab");
    const std::string basename_prefix = hpxfft::util::unique_basename_prefix("hpxfft/slab_gpu/");
    m.host_values = std::move(values_vec);
    hpxfft::util::check_equal_local_shape({ m.host_values.n_x(), m.host_values.n_y(), m.host_values.n_z() });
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
            transposed_out_,
            synchronize_after_upload_);
    m.broken = false;
    m.ready = true;
    m.initialized = true;
}

void hpxfft::fft3D::distributed::slab_gpu::initialize(const std::size_t nx,
                                                      const std::size_t ny,
                                                      const std::size_t nz,
                                                      const std::string COMM_FLAG,
                                                      const std::string /*PLAN_FLAG*/,
                                                      const int device)
{
    impl &m = *impl_;
    m.ready = false;
    m.initialized = false;
    hpxfft::util::check_comm_flag(COMM_FLAG, { "p2p", "all_to_all", "mailbox" }, "the 3D GPU slab");
    const std::string basename_prefix = hpxfft::util::unique_basename_prefix("hpxfft/slab_gpu/");
    // no data of the host API
    m.host_values = vector_3d();
    const std::size_t L = hpx::get_num_localities(hpx::launch::sync);
    hpxfft::util::check_equal_local_shape({ nx, ny, nz });
    if (nx == 0 || ny == 0 || nz == 0 || nx % L != 0)
    {
        throw std::invalid_argument(
            "the 3D GPU slab needs nx, ny and nz > 0 and nx divisible by the number of localities");
    }
    m.setup(nx / L, ny, nz / 2 + 1, nz, COMM_FLAG, basename_prefix, device, false, false, false);
    m.broken = false;
    m.initialized = true;
}

// The transform on the device: the input block in `buf` (n_x_local x ny padded rows), the result there too;
// everything on `s` (and the receive streams of the exchange, whose work is done when it returns). The plans are
// bound to `s`. Returns when all work is queued (suspends in the exchanges); ev_done marks the end on `s`.
hpxfft::fft3D::distributed::slab_gpu::impl::comm_times
hpxfft::fft3D::distributed::slab_gpu::impl::run(double2 *const buf, cudaStream_t s, const bool transposed)
{
    namespace gpu = hpxfft::util::gpu;
    impl &m = *this;
    const std::size_t L = m.num_localities, me = m.this_locality;
    const std::size_t xl = m.n_x_local, nyl = m.n_y_local, nx = m.dim_c_x, ny = m.dim_c_y, dcz = m.dim_c_z;
    double2 *const scr = m.scratch.data();
    auto *z_buf = reinterpret_cast<cufftDoubleComplex *>(buf);
    auto *z_scratch = reinterpret_cast<cufftDoubleComplex *>(scr);
    comm_times times;
    m.ex.begin();
    // the tail of the previous transform (on its stream, maybe another one) may still read the scratch buffer, which
    // the packing and the unpacking write
    HPXFFT_CUDA_CHECK(cudaStreamWaitEvent(s, m.ev_done.get(), 0));
    m.ex.streams_wait(m.ev_done.get());
    m.fft_z.set_stream(s);
    m.fft_y.set_stream(s);
    m.fft_x.set_stream(s);

    // ---- z and y transforms on the local x slab, no permutation needed (strided plans)
    m.fft_z.execute(reinterpret_cast<double *>(buf), z_buf);
    m.ev_z.record(s);
    for (std::size_t x = 0; x < xl; ++x)
    {
        cufftDoubleComplex *plane = z_buf + x * ny * dcz;
        m.fft_y.execute(plane, plane);
    }
    m.ev_y.record(s);
    {
        // ---- pack the blocks of y: block j holds the y rows [y_offsets[j], y_offsets[j + 1]) of every local x
        // plane, layout (x_local, y_block, z)
        std::vector<comm_row_t> rows(L);
        // the packing on s writes the rows: it must be done before they are freed (also by an exception); work queued
        // on s after the pack (by the caller too) is not waited for
        hpxfft::util::event_sync_guard rows_written(s);
        for (std::size_t j = 0; j < L; ++j)
        {
            const std::size_t count = m.y_offsets[j + 1] - m.y_offsets[j];
            if (j != me || m.all_to_all)
            {
                rows[j] = make_row(xl * count * dcz);
                gpu::copy_block(
                    buf + m.y_offsets[j] * dcz, ny * dcz, as_double2(rows[j]), count * dcz, xl, count * dcz, s);
            }
        }
        if (!m.all_to_all)
        {
            // the block of this locality does not leave the GPU: (x_local) x (y, z) -> (y, z) x (x)
            gpu::transpose_complex(buf + m.y_offsets[me] * dcz, ny * dcz, scr + me * xl, nx, xl, nyl * dcz, s);
        }
        m.ev_pack1.record(s);
        rows_written.mark();
        const auto start_first_comm = m.t.now();
        // a block from locality src is (x of src) x (y_local, z); it becomes the columns [src * xl, (src + 1) * xl) of
        // the rows (y_local, z) of the layout (y_local, z, x)
        m.ex.exchange(0,
                      rows,
                      m.ex.stream_future(s),
                      [scr, xl, nyl, nx, dcz](const std::size_t src, const double2 *block, cudaStream_t stream)
                      { gpu::transpose_complex(block, nyl * dcz, scr + src * xl, nx, xl, nyl * dcz, stream); });
        times.first = m.t.now() - start_first_comm;
        // the wait may resume this HPX thread on a worker thread with another current device
        m.set_device();
    }

    // ---- x transform: contiguous rows of length nx
    m.ev_pre_x.record(s);
    if (transposed)
    {
        // out of place: the result goes straight to the buffer, in the layout (y_local, z, x)
        m.fft_x.execute(z_scratch, z_buf);
        m.ev_x.record(s);
        m.ev_pack2.record(s);
    }
    else
    {
        m.fft_x.execute(z_scratch, z_scratch);
        m.ev_x.record(s);
        // blocks of x: block j holds the x columns [j * xl, (j + 1) * xl) of the rows (y_local, z); layout
        // (y_local, z, x_block)
        std::vector<comm_row_t> rows2(L);
        hpxfft::util::event_sync_guard rows2_written(s);
        for (std::size_t j = 0; j < L; ++j)
        {
            if (j != me || m.all_to_all)
            {
                rows2[j] = make_row(nyl * dcz * xl);
                gpu::copy_block(scr + j * xl, nx, as_double2(rows2[j]), xl, nyl * dcz, xl, s);
            }
        }
        if (!m.all_to_all)
        {
            gpu::transpose_complex(scr + me * xl, nx, buf + m.y_offsets[me] * dcz, ny * dcz, nyl * dcz, xl, s);
        }
        m.ev_pack2.record(s);
        rows2_written.mark();
        const auto start_second_comm = m.t.now();
        // a block from locality src is (y_src, z) x (x_local); it goes to the rows y_offsets[src] ... of every local x
        // plane: out[x][y_src_offset + y][z] = block[(y, z)][x]
        m.ex.exchange(1,
                      rows2,
                      m.ex.stream_future(s),
                      [&m, buf, xl, ny, dcz](const std::size_t src, const double2 *block, cudaStream_t stream)
                      {
                          const std::size_t count = m.y_offsets[src + 1] - m.y_offsets[src];
                          gpu::transpose_complex(
                              block, xl, buf + m.y_offsets[src] * dcz, ny * dcz, count * dcz, xl, stream);
                      });
        times.second = m.t.now() - start_second_comm;
        m.set_device();
    }
    // the unpacking on the receive streams is done (the exchange waited for it): the rest is on s
    m.ev_done.record(s);
    // every row sent to this locality was received: no slot of the mailbox is left
    m.ex.finish();
    return times;
}

hpxfft::fft3D::distributed::slab_gpu::vector_3d hpxfft::fft3D::distributed::slab_gpu::fft_3d_r2c()
{
    impl &m = *impl_;
    // rejections of the call itself leave the object (and a transform that runs) alone
    const hpxfft::util::busy_guard busy(m.busy, "fft_3d_r2c of the 3D GPU slab");
    if (m.ready && m.transposed_out_at_initialize != transposed_out_)
    {
        throw std::logic_error("set_transposed_output must be called before initialize");
    }
    hpxfft::util::begin_transform(m.ready, "fft_3d_r2c of the 3D GPU slab");
    try
    {
        return host_transform();
    }
    catch (...)
    {
        // a failure on this locality (in the exchange or anywhere else in the transform): the peers of the mailbox
        // exchange would wait for its rows
        m.ex.fail();
        m.broken = true;
        throw;
    }
}

// upload, run, download
hpxfft::fft3D::distributed::slab_gpu::vector_3d hpxfft::fft3D::distributed::slab_gpu::host_transform()
{
    impl &m = *impl_;
    const bool transposed = m.transposed_out_at_initialize;
    m.set_device();
    cudaStream_t s = m.stream.get();
    double2 *const buf = m.d_values.data();
    const auto start_total = m.t.now();
    // The result (the input buffer itself unless the output is transposed) and the page-locking of the host buffers
    // for their copies, which then run asynchronously at the full bandwidth (see host_registration.hpp). Declared in
    // this order: the registrations end first, once the stream has finished with the buffers.
    vector_3d result;
    const hpxfft::util::host_registration pinned_input(m.host_values.data(), m.host_values.size() * sizeof(real), s);
    std::optional<hpxfft::util::host_registration> pinned_output;

    // ---- upload
    m.ev_start.record(s);
    HPXFFT_CUDA_CHECK(
        cudaMemcpyAsync(buf, m.host_values.data(), m.host_values.size() * sizeof(real), cudaMemcpyHostToDevice, s));
    m.ev_h2d.record(s);
    double sync_time = 0.0;
    if (m.barrier)
    {
        m.ex.stream_future(s).get();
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
    m.ev_pre_d2h.record(s);
    if (transposed)
    {
        result = vector_3d(m.n_y_local, m.dim_c_z, 2 * m.dim_c_x, vector_3d::uninitialized);
        pinned_output.emplace(result.data(), result.size() * sizeof(real), s);
    }
    else
    {
        // the input buffer (same shape, no longer needed, page-locked) takes the result: its pages are mapped
        // already, a new buffer would be faulted in page by page by the copy
        result = std::move(m.host_values);
    }
    HPXFFT_CUDA_CHECK(cudaMemcpyAsync(result.data(), buf, result.size() * sizeof(real), cudaMemcpyDeviceToHost, s));
    m.ev_d2h.record(s);
    m.ex.stream_future(s).get();
    const auto stop_total = m.t.now();
    using ev = hpxfft::util::cuda_event;
    m.measurements["h2d"] = ev::elapsed(m.ev_start, m.ev_h2d);
    m.measurements["first_fftw"] = ev::elapsed(m.ev_h2d, m.ev_z);
    m.measurements["second_fftw"] = ev::elapsed(m.ev_z, m.ev_y);
    m.measurements["first_split"] = ev::elapsed(m.ev_y, m.ev_pack1);
    m.measurements["first_comm"] = comm.first;
    m.measurements["third_fftw"] = ev::elapsed(m.ev_pre_x, m.ev_x);
    m.measurements["second_split"] = transposed ? 0.0 : ev::elapsed(m.ev_x, m.ev_pack2);
    m.measurements["second_comm"] = comm.second;
    m.measurements["d2h"] = ev::elapsed(m.ev_pre_d2h, m.ev_d2h);
    m.measurements["total"] = stop_total - start_total;
    m.measurements["sync"] = sync_time;
    return result;
}

hpx::future<void> hpxfft::fft3D::distributed::slab_gpu::fft_3d_r2c_device(
    double *const data, const std::size_t capacity_doubles, CUstream_st *const stream)
{
    impl &m = *impl_;
    const std::string what = "fft_3d_r2c_device of the 3D GPU slab";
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
        return m.ex.stream_future(s).then([keep](hpx::future<void> &&done) { done.get(); });
    }
    catch (...)
    {
        // as in fft_3d_r2c: the peers of the mailbox exchange learn about the failure
        m.ex.fail();
        m.broken = true;
        throw;
    }
}

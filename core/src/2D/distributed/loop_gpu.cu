#include "../../../include/hpxfft/2D/distributed/loop_gpu.hpp"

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
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <hpx/async_cuda/cuda_future.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/collectives.hpp>
#include <hpx/modules/thrust.hpp>
#include <hpx/thrust/allocator.hpp>
#include <hpx/thrust/serialization/device_vector.hpp>
#include <hpx/timing/high_resolution_timer.hpp>
#include <optional>
#include <stdexcept>
#include <vector>

using hpxfft::util::as_double2;
using hpxfft::util::comm_row_t;
using hpxfft::util::make_row;
using hpxfft::util::select_device;

struct hpxfft::fft2D::distributed::loop_gpu::impl
{
    // parameters
    std::size_t n_x_local = 0, n_y_local = 0;
    std::size_t dim_r_y = 0, dim_c_y = 0, dim_c_x = 0;
    std::vector<std::size_t> y_offsets;
    std::size_t this_locality = 0, num_localities = 0;
    int device = 0;
    bool all_to_all = false;
    bool ready = false;        // host API: the data of initialize is here, one fft_2d_r2c allowed
    bool initialized = false;  // shape, plans, scratch and exchange are set up
    bool broken = false;       // a transform failed: initialize again
    std::atomic<bool> busy{ false };  // a transform of this object runs
    std::string basename;
    // GPU resources. Order matters: the streams outlive what was enqueued on them, the buffers and plans the streams.
    hpxfft::util::cuda_stream stream;
    hpxfft::util::cufft_adapter::r2c_many fft_r2c;
    hpxfft::util::cufft_adapter::c2c_many fft_c2c;
    hpxfft::util::device_buffer<char> work_area;
    hpxfft::util::device_buffer<double2> d_values;  // host API only: the data (buffer_doubles / 2 complex values)
    hpxfft::util::device_buffer<double2> scratch;   // n_y_local x dim_c_x complex: the transposed data
    vector_2d host_values;
    hpxfft::util::cuda_event ev_start, ev_h2d, ev_r2c, ev_pack1, ev_pre_c2c, ev_c2c, ev_pack2, ev_pre_d2h, ev_d2h;
    // end of the last transform on its stream: the next one (maybe on another stream) and the release of the scratch
    // buffer, plans and work area wait for it
    hpxfft::util::cuda_event ev_done;
    std::map<std::string, real> measurements;
    hpxfft::util::cuda_polling polling;
    std::optional<hpx::distributed::barrier> barrier;  // after the upload, see set_synchronize_after_upload
    hpxfft::util::device_exchange ex;                  // owns the receive streams and the communicator
    hpx::chrono::high_resolution_timer t = hpx::chrono::high_resolution_timer();

    ~impl() { wait_done(); }

    void set_device() const { HPXFFT_CUDA_CHECK(cudaSetDevice(device)); }

    hpx::future<void> stream_future(cudaStream_t s) const { return ex.stream_future(s); }

    // blocks until the last transform has left the GPU (its tail may run on a stream of the caller)
    void wait_done() noexcept
    {
        if (ev_done)
        {
            cudaEventSynchronize(ev_done.get());
        }
    }

    // complex values of the input block and of the output block
    std::size_t input_count() const { return n_x_local * dim_c_y; }

    std::size_t output_count(const bool transposed) const
    {
        return transposed ? n_y_local * dim_c_x : n_x_local * dim_c_y;
    }

    void setup(std::size_t nx_local,
               std::size_t c_y,
               std::size_t r_y,
               const std::string &COMM_FLAG,
               const std::string &basename_prefix,
               int requested_device,
               bool host_buffer,
               bool synchronize_after_upload);

    // host wall time of the two exchanges (0 if skipped)
    struct comm_times
    {
        double first = 0.0, second = 0.0;
    };

    comm_times run(double2 *buf, cudaStream_t s, bool transposed);
};

// one transform at a time per object
namespace
{
struct busy_guard
{
    explicit busy_guard(std::atomic<bool> &busy, const char *what) :
        busy_(busy)
    {
        if (busy_.exchange(true))
        {
            throw std::logic_error(std::string(what) + ": another transform of this object is running");
        }
    }

    busy_guard(const busy_guard &) = delete;
    busy_guard &operator=(const busy_guard &) = delete;

    ~busy_guard() { busy_.store(false); }

  private:
    std::atomic<bool> &busy_;
};
}  // namespace

hpxfft::fft2D::distributed::loop_gpu::loop_gpu() :
    impl_(std::make_unique<impl>())
{ }

hpxfft::fft2D::distributed::loop_gpu::~loop_gpu() = default;
hpxfft::fft2D::distributed::loop_gpu::loop_gpu(loop_gpu &&) noexcept = default;
hpxfft::fft2D::distributed::loop_gpu &hpxfft::fft2D::distributed::loop_gpu::operator=(loop_gpu &&) noexcept = default;

std::size_t hpxfft::fft2D::distributed::loop_gpu::local_y_count() const
{
    hpxfft::util::require_initialized(impl_->initialized, "local_y_count of the 2D GPU loop");
    return impl_->n_y_local;
}

std::size_t hpxfft::fft2D::distributed::loop_gpu::local_y_offset() const
{
    hpxfft::util::require_initialized(impl_->initialized, "local_y_offset of the 2D GPU loop");
    return impl_->y_offsets[impl_->this_locality];
}

hpxfft::util::local_layout hpxfft::fft2D::distributed::loop_gpu::layout() const
{
    const impl &m = *impl_;
    hpxfft::util::require_initialized(m.initialized, "layout of the 2D GPU loop");
    hpxfft::util::local_layout l;
    l.in_rows = m.n_x_local;
    l.in_row_len = 2 * m.dim_c_y;
    l.in_offset = m.this_locality * m.n_x_local;
    l.transposed = transposed_out_;
    l.out_n0 = transposed_out_ ? m.n_y_local : m.n_x_local;
    l.out_n1 = transposed_out_ ? m.dim_c_x : m.dim_c_y;
    l.out_n2 = 1;
    l.out_offset = transposed_out_ ? m.y_offsets[m.this_locality] : l.in_offset;
    l.buffer_doubles = 2 * std::max(m.input_count(), m.output_count(transposed_out_));
    return l;
}

hpxfft::real hpxfft::fft2D::distributed::loop_gpu::get_measurement(const std::string &name) const
{
    return hpxfft::util::get_measurement(impl_->measurements, name);
}

// Shape, plans, scratch (and with host_buffer the device buffer of the host API) and exchange. Collective.
void hpxfft::fft2D::distributed::loop_gpu::impl::setup(
    const std::size_t nx_local,
    const std::size_t c_y,
    const std::size_t r_y,
    const std::string &COMM_FLAG,
    const std::string &basename_prefix,
    const int requested_device,
    const bool host_buffer,
    const bool synchronize_after_upload)
{
    this_locality = hpx::get_locality_id();
    num_localities = hpx::get_num_localities(hpx::launch::sync);
    n_x_local = nx_local;
    dim_c_x = n_x_local * num_localities;
    dim_c_y = c_y;
    dim_r_y = r_y;
    if (dim_c_y < num_localities)
    {
        throw std::invalid_argument("Number of complex values in y (ny / 2 + 1) is smaller than the number of localities");
    }
    all_to_all = COMM_FLAG == "all_to_all";
    if (all_to_all && num_localities < 3)
    {
        // below three sites HPX routes all_to_all through a root: every row would pass through one GPU
        throw std::invalid_argument("the 2D GPU loop supports all_to_all only for at least three localities (use p2p)");
    }
    y_offsets = hpxfft::util::block_offsets(dim_c_y, num_localities);
    n_y_local = y_offsets[this_locality + 1] - y_offsets[this_locality];
    // GPU resources of a previous initialize first, once its last transform has left the GPU
    wait_done();
    fft_r2c = hpxfft::util::cufft_adapter::r2c_many();
    fft_c2c = hpxfft::util::cufft_adapter::c2c_many();
    work_area = hpxfft::util::device_buffer<char>();
    d_values = hpxfft::util::device_buffer<double2>();
    scratch = hpxfft::util::device_buffer<double2>();
    ex.reset();
    device = select_device(requested_device);
    set_device();
    stream = hpxfft::util::cuda_stream(true);
    ev_start = hpxfft::util::cuda_event(true);
    ev_h2d = hpxfft::util::cuda_event(true);
    ev_r2c = hpxfft::util::cuda_event(true);
    ev_pack1 = hpxfft::util::cuda_event(true);
    ev_pre_c2c = hpxfft::util::cuda_event(true);
    ev_c2c = hpxfft::util::cuda_event(true);
    ev_pack2 = hpxfft::util::cuda_event(true);
    ev_pre_d2h = hpxfft::util::cuda_event(true);
    ev_d2h = hpxfft::util::cuda_event(true);
    ev_done = hpxfft::util::cuda_event(true);
    if (!polling)
    {
        // futures of CUDA events need the polling loop
        polling = hpxfft::util::cuda_polling::acquire();
    }
    // plans
    hpx::chrono::high_resolution_timer timer;
    // every value checked to fit the int of the plan API
    using hpxfft::util::cufft_adapter::plan_int;
    constexpr const char *what = "the 2D GPU loop";
    // r2c in y-direction on the padded rows, in place
    fft_r2c.plan(plan_int(dim_r_y, what),
                 plan_int(n_x_local, what),
                 1,
                 plan_int(2 * dim_c_y, what),
                 1,
                 plan_int(dim_c_y, what),
                 stream.get());
    // c2c in x-direction on the contiguous rows of the transposed matrix (in place, or out of place into the
    // buffer for the transposed output)
    fft_c2c.plan(plan_int(dim_c_x, what),
                 plan_int(n_y_local, what),
                 1,
                 plan_int(dim_c_x, what),
                 hpxfft::util::cufft_adapter::direction::forward,
                 stream.get());
    const std::size_t work_bytes = std::max(fft_r2c.work_size(), fft_c2c.work_size());
    if (work_bytes > 0)
    {
        work_area = hpxfft::util::device_buffer<char>(work_bytes, stream.get());
        fft_r2c.set_work_area(work_area.data());
        fft_c2c.set_work_area(work_area.data());
    }
    if (host_buffer)
    {
        // room for either output (set_transposed_output may change until the transform)
        d_values = hpxfft::util::device_buffer<double2>(std::max(input_count(), output_count(true)), stream.get());
    }
    scratch = hpxfft::util::device_buffer<double2>(n_y_local * dim_c_x, stream.get());
    HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    measurements["plan"] = timer.elapsed();
    measurements["plan_flops"] = fft_r2c.flops() + fft_c2c.flops();
    // streams and communicator of the exchange (the p2p exchange creates a channel communicator, the all_to_all of HPX
    // creates its own by name)
    basename = basename_prefix + "0";
    ex.initialize(basename, num_localities, this_locality, device, COMM_FLAG);
    barrier.reset();
    if (synchronize_after_upload)
    {
        barrier.emplace(basename_prefix + "barrier");
    }
}

void hpxfft::fft2D::distributed::loop_gpu::initialize(
    vector_2d values_vec,
    const std::string COMM_FLAG,
    const std::string /*PLAN_FLAG*/,
    const std::size_t ny,
    const int device)
{
    impl &m = *impl_;
    m.ready = false;
    m.initialized = false;
    // reject an unsupported run flag before any collective operation (the flag is the same on all localities)
    hpxfft::util::check_comm_flag(COMM_FLAG, { "p2p", "all_to_all", "mailbox" }, "the 2D GPU loop");
    const std::string basename_prefix = hpxfft::util::unique_basename_prefix("hpxfft/2d_gpu/");
    m.host_values = std::move(values_vec);
    hpxfft::util::check_equal_local_shape({ m.host_values.n_row(), m.host_values.n_col() });
    if (m.host_values.n_col() % 2 != 0)
    {
        // the rows are addressed in whole complex values (the upload copies all n_col values of a row)
        throw std::invalid_argument("the row length of the data (2 * (ny / 2 + 1) values) must be even");
    }
    const std::size_t c_y = m.host_values.n_col() / 2;
    m.setup(m.host_values.n_row(),
            c_y,
            hpxfft::util::real_length(c_y, ny, "ny"),
            COMM_FLAG,
            basename_prefix,
            device,
            true,
            synchronize_after_upload_);
    m.broken = false;
    m.ready = true;
    m.initialized = true;
}

void hpxfft::fft2D::distributed::loop_gpu::initialize(
    const std::size_t nx, const std::size_t ny, const std::string COMM_FLAG, const std::string /*PLAN_FLAG*/, const int device)
{
    impl &m = *impl_;
    m.ready = false;
    m.initialized = false;
    hpxfft::util::check_comm_flag(COMM_FLAG, { "p2p", "all_to_all", "mailbox" }, "the 2D GPU loop");
    const std::string basename_prefix = hpxfft::util::unique_basename_prefix("hpxfft/2d_gpu/");
    // no data of the host API
    m.host_values = vector_2d();
    const std::size_t L = hpx::get_num_localities(hpx::launch::sync);
    hpxfft::util::check_equal_local_shape({ nx, ny });
    if (nx == 0 || ny == 0 || nx % L != 0)
    {
        throw std::invalid_argument("the 2D GPU loop needs nx and ny > 0 and nx divisible by the number of localities");
    }
    m.setup(nx / L, ny / 2 + 1, ny, COMM_FLAG, basename_prefix, device, false, false);
    m.broken = false;
    m.initialized = true;
}

// The transform on the device: the input block in `buf` (n_x_local padded rows), the result there too; everything on
// `s` (and the receive streams of the exchange, whose work is done when it returns). The plans are bound to `s`.
// Returns when all work is queued (suspends in the exchanges); ev_done marks the end on `s`.
hpxfft::fft2D::distributed::loop_gpu::impl::comm_times
hpxfft::fft2D::distributed::loop_gpu::impl::run(double2 *const buf, cudaStream_t s, const bool transposed)
{
    namespace gpu = hpxfft::util::gpu;
    impl &m = *this;
    const std::size_t L = m.num_localities, me = m.this_locality;
    const std::size_t nxl = m.n_x_local, nyl = m.n_y_local, dcx = m.dim_c_x, dcy = m.dim_c_y;
    const std::size_t x_offset_me = me * nxl;
    auto *z_buf = reinterpret_cast<cufftDoubleComplex *>(buf);
    auto *z_scratch = reinterpret_cast<cufftDoubleComplex *>(m.scratch.data());
    comm_times times;
    m.ex.begin();
    // the tail of the previous transform (on its stream, maybe another one) may still read the scratch buffer, which
    // the packing and the unpacking write
    HPXFFT_CUDA_CHECK(cudaStreamWaitEvent(s, m.ev_done.get(), 0));
    m.ex.streams_wait(m.ev_done.get());
    m.fft_r2c.set_stream(s);
    m.fft_c2c.set_stream(s);

    // ---- first dimension: r2c, pack
    m.fft_r2c.execute(reinterpret_cast<double *>(buf), z_buf);
    m.ev_r2c.record(s);
    {
        // rows for the other localities: block j holds the y columns [y_offsets[j], y_offsets[j + 1]) of every local row
        std::vector<comm_row_t> rows(L);
        // the packing on s writes the rows: it must be done before they are freed (also by an exception); work queued
        // on s after the pack (by the caller too) is not waited for
        hpxfft::util::event_sync_guard rows_written(s);
        for (std::size_t j = 0; j < L; ++j)
        {
            const std::size_t count = m.y_offsets[j + 1] - m.y_offsets[j];
            if (j != me || m.all_to_all)
            {
                rows[j] = make_row(nxl * count);
                gpu::copy_block(buf + m.y_offsets[j], dcy, as_double2(rows[j]), count, nxl, count, s);
            }
        }
        if (!m.all_to_all)
        {
            // the block of this locality does not leave the GPU: transpose it from the result of the r2c directly
            gpu::transpose_complex(buf + m.y_offsets[me], dcy, m.scratch.data() + x_offset_me, dcx, nxl, nyl, s);
        }
        m.ev_pack1.record(s);
        rows_written.mark();
        const auto start_first_comm = m.t.now();
        // blocks arrive as (n_x_local x y_count of this locality) from locality src: transpose into columns of x block
        // src
        m.ex.exchange(0,
                      rows,
                      m.stream_future(s),
                      [&m, nxl, nyl, dcx](const std::size_t src, const double2 *block, cudaStream_t stream)
                      { gpu::transpose_complex(block, nyl, m.scratch.data() + src * nxl, dcx, nxl, nyl, stream); });
        times.first = m.t.now() - start_first_comm;
        // the wait may resume this HPX thread on a worker thread with another current device
        m.set_device();
    }

    // ---- second dimension: c2c along x on the contiguous rows
    m.ev_pre_c2c.record(s);
    if (transposed)
    {
        // out of place: the result goes straight to the buffer, in the layout (y_local, x)
        m.fft_c2c.execute(z_scratch, z_buf);
        m.ev_c2c.record(s);
        m.ev_pack2.record(s);
    }
    else
    {
        m.fft_c2c.execute(z_scratch, z_scratch);
        m.ev_c2c.record(s);
        // blocks of x: block j holds the x columns [j * n_x_local, (j + 1) * n_x_local) of every row of this locality
        std::vector<comm_row_t> rows2(L);
        hpxfft::util::event_sync_guard rows2_written(s);
        for (std::size_t j = 0; j < L; ++j)
        {
            if (j != me || m.all_to_all)
            {
                rows2[j] = make_row(nyl * nxl);
                gpu::copy_block(m.scratch.data() + j * nxl, dcx, as_double2(rows2[j]), nxl, nyl, nxl, s);
            }
        }
        if (!m.all_to_all)
        {
            gpu::transpose_complex(m.scratch.data() + x_offset_me, dcx, buf + m.y_offsets[me], dcy, nyl, nxl, s);
        }
        m.ev_pack2.record(s);
        rows2_written.mark();
        const auto start_second_comm = m.t.now();
        // block from locality src: (y_count of src) x n_x_local; transposed into the columns of y block src of the rows
        m.ex.exchange(1,
                      rows2,
                      m.stream_future(s),
                      [&m, nxl, dcy, buf](const std::size_t src, const double2 *block, cudaStream_t stream)
                      {
                          const std::size_t count = m.y_offsets[src + 1] - m.y_offsets[src];
                          gpu::transpose_complex(block, nxl, buf + m.y_offsets[src], dcy, count, nxl, stream);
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

hpxfft::fft2D::distributed::loop_gpu::vector_2d hpxfft::fft2D::distributed::loop_gpu::fft_2d_r2c()
{
    impl &m = *impl_;
    // rejections of the call itself leave the object (and a transform that runs) alone
    const busy_guard busy(m.busy, "fft_2d_r2c of the 2D GPU loop");
    hpxfft::util::begin_transform(m.ready, "fft_2d_r2c of the 2D GPU loop");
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
hpxfft::fft2D::distributed::loop_gpu::vector_2d hpxfft::fft2D::distributed::loop_gpu::host_transform()
{
    impl &m = *impl_;
    const bool transposed = transposed_out_;
    m.set_device();
    cudaStream_t s = m.stream.get();
    double2 *const buf = m.d_values.data();
    const auto start_total = m.t.now();
    // The result (the input buffer itself unless the output is transposed) and the page-locking of the host buffers
    // for their copies, which then run asynchronously at the full bandwidth (see host_registration.hpp). Declared in
    // this order: the registrations end first, once the stream has finished with the buffers.
    vector_2d result;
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
        m.stream_future(s).get();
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
        result = vector_2d(m.n_y_local, 2 * m.dim_c_x, vector_2d::uninitialized);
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
    m.stream_future(s).get();
    const auto stop_total = m.t.now();
    using ev = hpxfft::util::cuda_event;
    m.measurements["h2d"] = ev::elapsed(m.ev_start, m.ev_h2d);
    m.measurements["first_fftw"] = ev::elapsed(m.ev_h2d, m.ev_r2c);
    m.measurements["first_split"] = ev::elapsed(m.ev_r2c, m.ev_pack1);
    m.measurements["first_comm"] = comm.first;
    m.measurements["first_trans"] = 0.0;
    m.measurements["second_fftw"] = ev::elapsed(m.ev_pre_c2c, m.ev_c2c);
    m.measurements["second_split"] = transposed ? 0.0 : ev::elapsed(m.ev_c2c, m.ev_pack2);
    m.measurements["second_comm"] = comm.second;
    m.measurements["second_trans"] = 0.0;
    m.measurements["d2h"] = ev::elapsed(m.ev_pre_d2h, m.ev_d2h);
    m.measurements["total"] = stop_total - start_total;
    m.measurements["sync"] = sync_time;
    return result;
}

hpx::future<void> hpxfft::fft2D::distributed::loop_gpu::fft_2d_r2c_device(
    double *const data, const std::size_t capacity_doubles, CUstream_st *const stream)
{
    impl &m = *impl_;
    constexpr const char *what = "fft_2d_r2c_device of the 2D GPU loop";
    if (!m.initialized)
    {
        throw std::logic_error(std::string(what) + " needs a successful initialize: call initialize first");
    }
    if (m.broken)
    {
        throw std::logic_error(std::string(what) + ": a previous transform failed, initialize again");
    }
    const busy_guard busy(m.busy, what);
    // the device is current while this call works; it is set again after every suspension (see run)
    const hpxfft::util::device_guard device(m.device);
    // the arguments are checked before any communication (pass the same kind of buffer on every locality: peers of
    // a locality that rejects its arguments wait in their exchange)
    if (data == nullptr)
    {
        throw std::invalid_argument(std::string(what) + ": the buffer is a null pointer");
    }
    if (reinterpret_cast<std::uintptr_t>(data) % alignof(double2) != 0)
    {
        throw std::invalid_argument(std::string(what) + ": the buffer is not 16 byte aligned (double2)");
    }
    const std::size_t needed = layout().buffer_doubles;
    if (capacity_doubles < needed)
    {
        throw std::invalid_argument(std::string(what) + ": the capacity of the buffer (" + std::to_string(capacity_doubles)
                                    + " doubles) is smaller than layout().buffer_doubles ("
                                    + std::to_string(needed) + ")");
    }
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, data) != cudaSuccess)
    {
        (void) cudaGetLastError();
        throw std::invalid_argument(std::string(what) + ": the buffer is not memory known to CUDA");
    }
    if (attr.type == cudaMemoryTypeManaged)
    {
        throw std::invalid_argument(std::string(what) + ": the buffer is managed memory (plain device memory needed)");
    }
    if (attr.type != cudaMemoryTypeDevice)
    {
        throw std::invalid_argument(std::string(what) + ": the buffer is not device memory");
    }
    if (attr.device != m.device)
    {
        throw std::invalid_argument(std::string(what) + ": the buffer is on device " + std::to_string(attr.device)
                                    + ", the transform runs on device " + std::to_string(m.device));
    }
    cudaStream_t s = stream != nullptr ? stream : m.stream.get();
#if CUDART_VERSION >= 12080
    if (stream != nullptr)
    {
        int stream_device = -1;
        if (cudaStreamGetDevice(s, &stream_device) != cudaSuccess || stream_device != m.device)
        {
            (void) cudaGetLastError();
            throw std::invalid_argument(std::string(what) + ": the stream does not belong to device "
                                        + std::to_string(m.device));
        }
    }
#endif
    try
    {
        m.run(reinterpret_cast<double2 *>(data), s, transposed_out_);
        // the future keeps the polling of the CUDA events alive, also if the object is destroyed before it is ready
        auto keep = std::make_shared<hpxfft::util::cuda_polling>(hpxfft::util::cuda_polling::acquire());
        return m.stream_future(s).then([keep](hpx::future<void> &&done) { done.get(); });
    }
    catch (...)
    {
        // as in fft_2d_r2c: the peers of the mailbox exchange learn about the failure
        m.ex.fail();
        m.broken = true;
        throw;
    }
}

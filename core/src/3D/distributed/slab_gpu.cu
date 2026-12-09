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
#include <hpx/hpx_init.hpp>
#include <hpx/timing/high_resolution_timer.hpp>
#include <optional>

using hpxfft::util::as_double2;
using hpxfft::util::comm_row_t;
using hpxfft::util::make_row;

struct hpxfft::fft3D::distributed::slab_gpu::impl
{
    // parameters
    std::size_t n_x_local = 0, n_y_local = 0;
    std::size_t dim_r_z = 0, dim_c_z = 0, dim_c_y = 0, dim_c_x = 0;
    std::vector<std::size_t> y_offsets;
    std::size_t this_locality = 0, num_localities = 0;
    int device = 0;
    bool all_to_all = false;
    bool ready = false;
    bool initialized = false;
    bool transposed_out_at_initialize = false;
    // GPU resources. Order matters: the stream outlives what was enqueued on it, the buffers and plans the stream.
    hpxfft::util::cuda_stream stream;
    hpxfft::util::cufft_adapter::r2c_many fft_z;
    hpxfft::util::cufft_adapter::c2c_many fft_y, fft_x;
    hpxfft::util::device_buffer<char> work_area;
    hpxfft::util::device_buffer<double2> d_values;  // n_x_local x ny x dim_c_z complex (padded real input)
    hpxfft::util::device_buffer<double2> d_trans;   // n_y_local x dim_c_z x nx complex
    vector_3d host_values;
    hpxfft::util::cuda_event ev_start, ev_h2d, ev_z, ev_y, ev_pack1, ev_pre_x, ev_x, ev_pack2, ev_pre_d2h, ev_d2h;
    std::map<std::string, real> measurements;
    hpxfft::util::cuda_polling polling;
    std::optional<hpx::distributed::barrier> barrier;  // after the upload, see set_synchronize_after_upload
    hpxfft::util::device_exchange ex;
    hpx::chrono::high_resolution_timer t = hpx::chrono::high_resolution_timer();

    void set_device() const { HPXFFT_CUDA_CHECK(cudaSetDevice(device)); }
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

hpxfft::real hpxfft::fft3D::distributed::slab_gpu::get_measurement(const std::string &name) const
{
    return hpxfft::util::get_measurement(impl_->measurements, name);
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
    m.this_locality = hpx::get_locality_id();
    m.num_localities = hpx::get_num_localities(hpx::launch::sync);
    m.n_x_local = m.host_values.n_x();
    m.dim_c_x = m.n_x_local * m.num_localities;
    m.dim_c_y = m.host_values.n_y();
    if (m.host_values.n_z() % 2 != 0)
    {
        throw std::invalid_argument("the row length of the data (2 * (nz / 2 + 1) values) must be even");
    }
    m.dim_c_z = m.host_values.n_z() / 2;
    m.dim_r_z = hpxfft::util::real_length(m.dim_c_z, nz, "nz");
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
    m.transposed_out_at_initialize = transposed_out_;
    // GPU resources of a previous initialize first
    m.fft_z = hpxfft::util::cufft_adapter::r2c_many();
    m.fft_y = hpxfft::util::cufft_adapter::c2c_many();
    m.fft_x = hpxfft::util::cufft_adapter::c2c_many();
    m.work_area = hpxfft::util::device_buffer<char>();
    m.d_values = hpxfft::util::device_buffer<double2>();
    m.d_trans = hpxfft::util::device_buffer<double2>();
    m.ex.reset();
    m.device = hpxfft::util::select_device(device);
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
           &m.ev_d2h })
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
    // c2c in x-direction on the contiguous rows of the exchanged layout (y_local, z, x)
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
    m.d_values = hpxfft::util::device_buffer<double2>(m.n_x_local * m.dim_c_y * m.dim_c_z, m.stream.get());
    m.d_trans = hpxfft::util::device_buffer<double2>(m.n_y_local * m.dim_c_z * m.dim_c_x, m.stream.get());
    HPXFFT_CUDA_CHECK(cudaStreamSynchronize(m.stream.get()));
    m.measurements["plan"] = timer.elapsed();
    m.measurements["plan_flops"] = m.fft_z.flops() + m.n_x_local * m.fft_y.flops() + m.fft_x.flops();
    m.ex.initialize(basename_prefix + "0", m.num_localities, m.this_locality, m.device, COMM_FLAG);
    m.barrier.reset();
    if (synchronize_after_upload_)
    {
        m.barrier.emplace(basename_prefix + "barrier");
    }
    m.ready = true;
    m.initialized = true;
}

hpxfft::fft3D::distributed::slab_gpu::vector_3d hpxfft::fft3D::distributed::slab_gpu::fft_3d_r2c()

try
{
    impl &m = *impl_;
    if (m.ready && m.transposed_out_at_initialize != transposed_out_)
    {
        throw std::logic_error("set_transposed_output must be called before initialize");
    }
    hpxfft::util::begin_transform(m.ready, "fft_3d_r2c of the 3D GPU slab");
    namespace gpu = hpxfft::util::gpu;
    const std::size_t L = m.num_localities, me = m.this_locality;
    const std::size_t xl = m.n_x_local, nyl = m.n_y_local, nx = m.dim_c_x, ny = m.dim_c_y, dcz = m.dim_c_z;
    m.set_device();
    cudaStream_t s = m.stream.get();
    auto *z_values = reinterpret_cast<cufftDoubleComplex *>(m.d_values.data());
    auto *z_trans = reinterpret_cast<cufftDoubleComplex *>(m.d_trans.data());
    const auto start_total = m.t.now();
    // The result (the input buffer itself unless the output is transposed) and the page-locking of the host buffers
    // for their copies, which then run asynchronously at the full bandwidth (see host_registration.hpp). Declared in
    // this order: the registrations end first, once the stream has finished with the buffers.
    vector_3d result;
    const hpxfft::util::host_registration pinned_input(m.host_values.data(), m.host_values.size() * sizeof(real), s);
    std::optional<hpxfft::util::host_registration> pinned_output;

    // ---- z and y transforms on the local x slab, no permutation needed (strided plans)
    m.ev_start.record(s);
    HPXFFT_CUDA_CHECK(cudaMemcpyAsync(
        m.d_values.data(), m.host_values.data(), m.host_values.size() * sizeof(real), cudaMemcpyHostToDevice, s));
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
    m.fft_z.execute(reinterpret_cast<double *>(m.d_values.data()), z_values);
    m.ev_z.record(s);
    for (std::size_t x = 0; x < xl; ++x)
    {
        cufftDoubleComplex *plane = z_values + x * ny * dcz;
        m.fft_y.execute(plane, plane);
    }
    m.ev_y.record(s);
    // ---- pack the blocks of y: block j holds the y rows [y_offsets[j], y_offsets[j + 1]) of every local x plane,
    // layout (x_local, y_block, z)
    std::vector<comm_row_t> rows(L);
    // the packing on s writes the rows: it must be done before they are freed (also by an exception)
    const hpxfft::util::stream_sync_guard rows_written(s);
    for (std::size_t j = 0; j < L; ++j)
    {
        const std::size_t count = m.y_offsets[j + 1] - m.y_offsets[j];
        if (j != me || m.all_to_all)
        {
            rows[j] = make_row(xl * count * dcz);
            gpu::copy_block(m.d_values.data() + m.y_offsets[j] * dcz,
                            ny * dcz,
                            as_double2(rows[j]),
                            count * dcz,
                            xl,
                            count * dcz,
                            s);
        }
    }
    if (!m.all_to_all)
    {
        // the block of this locality does not leave the GPU: (x_local) x (y, z) -> (y, z) x (x)
        gpu::transpose_complex(
            m.d_values.data() + m.y_offsets[me] * dcz, ny * dcz, m.d_trans.data() + me * xl, nx, xl, nyl * dcz, s);
    }
    m.ev_pack1.record(s);
    const auto start_first_comm = m.t.now();
    // a block from locality src is (x of src) x (y_local, z); it becomes the columns [src * xl, (src + 1) * xl) of the
    // rows (y_local, z) of the layout (y_local, z, x)
    m.ex.exchange(0,
                  rows,
                  m.ex.stream_future(s),
                  [&m, xl, nyl, nx, dcz](const std::size_t src, const double2 *block, cudaStream_t stream) {
                      gpu::transpose_complex(block, nyl * dcz, m.d_trans.data() + src * xl, nx, xl, nyl * dcz, stream);
                  });
    const auto stop_first_comm = m.t.now();
    m.set_device();

    // ---- x transform: contiguous rows of length nx
    m.ev_pre_x.record(s);
    m.fft_x.execute(z_trans, z_trans);
    m.ev_x.record(s);
    const bool transposed = m.transposed_out_at_initialize;
    double start_second_comm = 0.0, stop_second_comm = 0.0;
    if (transposed)
    {
        m.ev_pack2.record(s);
        m.ev_pre_d2h.record(s);
        result = vector_3d(nyl, dcz, 2 * nx, vector_3d::uninitialized);
        pinned_output.emplace(result.data(), result.size() * sizeof(real), s);
        HPXFFT_CUDA_CHECK(
            cudaMemcpyAsync(result.data(), m.d_trans.data(), result.size() * sizeof(real), cudaMemcpyDeviceToHost, s));
        m.ev_d2h.record(s);
        m.ex.stream_future(s).get();
    }
    else
    {
        // blocks of x: block j holds the x columns [j * xl, (j + 1) * xl) of the rows (y_local, z); layout
        // (y_local, z, x_block)
        std::vector<comm_row_t> rows2(L);
        // the packing on s writes the rows: it must be done before they are freed (also by an exception)
        const hpxfft::util::stream_sync_guard rows2_written(s);
        for (std::size_t j = 0; j < L; ++j)
        {
            if (j != me || m.all_to_all)
            {
                rows2[j] = make_row(nyl * dcz * xl);
                gpu::copy_block(m.d_trans.data() + j * xl, nx, as_double2(rows2[j]), xl, nyl * dcz, xl, s);
            }
        }
        if (!m.all_to_all)
        {
            gpu::transpose_complex(
                m.d_trans.data() + me * xl, nx, m.d_values.data() + m.y_offsets[me] * dcz, ny * dcz, nyl * dcz, xl, s);
        }
        m.ev_pack2.record(s);
        start_second_comm = m.t.now();
        // a block from locality src is (y_src, z) x (x_local); it goes to the rows y_offsets[src] ... of every local x
        // plane: out[x][y_src_offset + y][z] = block[(y, z)][x]
        m.ex.exchange(1,
                      rows2,
                      m.ex.stream_future(s),
                      [&m, xl, ny, dcz](const std::size_t src, const double2 *block, cudaStream_t stream)
                      {
                          const std::size_t count = m.y_offsets[src + 1] - m.y_offsets[src];
                          gpu::transpose_complex(
                              block, xl, m.d_values.data() + m.y_offsets[src] * dcz, ny * dcz, count * dcz, xl, stream);
                      });
        stop_second_comm = m.t.now();
        m.set_device();
        m.ev_pre_d2h.record(s);
        // the input buffer (same shape, no longer needed, page-locked) takes the result: its pages are mapped
        // already, a new buffer would be faulted in page by page by the copy
        result = std::move(m.host_values);
        HPXFFT_CUDA_CHECK(
            cudaMemcpyAsync(result.data(), m.d_values.data(), result.size() * sizeof(real), cudaMemcpyDeviceToHost, s));
        m.ev_d2h.record(s);
        m.ex.stream_future(s).get();
    }
    const auto stop_total = m.t.now();
    using ev = hpxfft::util::cuda_event;
    m.measurements["h2d"] = ev::elapsed(m.ev_start, m.ev_h2d);
    m.measurements["first_fftw"] = ev::elapsed(m.ev_h2d, m.ev_z);
    m.measurements["second_fftw"] = ev::elapsed(m.ev_z, m.ev_y);
    m.measurements["first_split"] = ev::elapsed(m.ev_y, m.ev_pack1);
    m.measurements["first_comm"] = stop_first_comm - start_first_comm;
    m.measurements["third_fftw"] = ev::elapsed(m.ev_pre_x, m.ev_x);
    m.measurements["second_split"] = transposed ? 0.0 : ev::elapsed(m.ev_x, m.ev_pack2);
    m.measurements["second_comm"] = transposed ? 0.0 : stop_second_comm - start_second_comm;
    m.measurements["d2h"] = ev::elapsed(m.ev_pre_d2h, m.ev_d2h);
    m.measurements["total"] = stop_total - start_total;
    m.measurements["sync"] = sync_time;
    // every row sent to this locality was received: no slot of the mailbox is left
    m.ex.finish();
    return result;
}
catch (...)
{
    // a failure on this locality (in the exchange or anywhere else in the transform): the peers of the mailbox
    // exchange would wait for its rows
    impl_->ex.fail();
    throw;
}

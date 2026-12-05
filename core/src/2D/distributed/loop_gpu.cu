#include "../../../include/hpxfft/2D/distributed/loop_gpu.hpp"

#include "../../../include/hpxfft/util/adapter_cufft.hpp"
#include "../../../include/hpxfft/util/blocks.hpp"
#include "../../../include/hpxfft/util/check_shape.hpp"
#include "../../../include/hpxfft/util/comm_basename.hpp"
#include "../../../include/hpxfft/util/comm_flag.hpp"
#include "../../../include/hpxfft/util/cuda_stream.hpp"
#include "../../../include/hpxfft/util/device_buffer.hpp"
#include "../../../include/hpxfft/util/gpu_kernels.hpp"
#include "../../../include/hpxfft/util/measurement.hpp"
#include "../../../include/hpxfft/util/real_length.hpp"
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <hpx/async_cuda/cuda_future.hpp>
#include <hpx/async_cuda/cuda_polling_helper.hpp>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/collectives.hpp>
#include <hpx/modules/thrust.hpp>
#include <hpx/thrust/allocator.hpp>
#include <hpx/thrust/serialization/device_vector.hpp>
#include <hpx/timing/high_resolution_timer.hpp>
#include <optional>
#include <stdexcept>
#include <vector>

namespace
{
// Rows of the exchange: interleaved (re, im) doubles in pooled device memory; HPX sends them as device chunks.
using comm_row_t = hpx::thrust::device_vector<double>;

const double2 *as_double2(const comm_row_t &row)
{
    return reinterpret_cast<const double2 *>(thrust::raw_pointer_cast(row.data()));
}

double2 *as_double2(comm_row_t &row) { return reinterpret_cast<double2 *>(thrust::raw_pointer_cast(row.data())); }

// A row of `count` complex values. Thrust fills a new vector on the default stream of this thread; our streams do not
// synchronize with it, so wait for it here before another stream writes the row.
comm_row_t make_row(const std::size_t count)
{
    comm_row_t row;
    row.resize(2 * count);
    HPXFFT_CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return row;
}

int select_device(const int requested)
{
    int count = 0;
    HPXFFT_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0)
    {
        throw std::runtime_error("loop_gpu: no CUDA device");
    }
    if (requested >= 0)
    {
        if (requested >= count)
        {
            throw std::invalid_argument("loop_gpu: device " + std::to_string(requested) + " does not exist");
        }
        return requested;
    }
    if (count > 1)
    {
        if (const char *local = std::getenv("SLURM_LOCALID"))
        {
            return std::atoi(local) % count;
        }
    }
    int current = 0;
    HPXFFT_CUDA_CHECK(cudaGetDevice(&current));
    return current;
}
}  // namespace

struct hpxfft::fft2D::distributed::loop_gpu::impl
{
    // parameters
    std::size_t n_x_local = 0, n_y_local = 0;
    std::size_t dim_r_y = 0, dim_c_y = 0, dim_c_x = 0;
    std::vector<std::size_t> y_offsets;
    std::size_t this_locality = 0, num_localities = 0;
    int device = 0;
    bool all_to_all = false;
    bool ready = false;
    bool initialized = false;
    std::string basename;
    // GPU resources. Order matters: the streams outlive what was enqueued on them, the buffers and plans the streams.
    hpxfft::util::cuda_stream stream;
    std::vector<hpxfft::util::cuda_stream> recv_streams;  // one per source locality
    hpxfft::util::cufft_adapter::r2c_many fft_r2c;
    hpxfft::util::cufft_adapter::c2c_many fft_c2c;
    hpxfft::util::device_buffer<char> work_area;
    hpxfft::util::device_buffer<double2> d_values;  // n_x_local x dim_c_y complex (padded real rows on input)
    hpxfft::util::device_buffer<double2> d_trans;   // n_y_local x dim_c_x complex
    vector_2d host_values;
    vector_2d host_trans;
    hpxfft::util::cuda_event ev_start, ev_h2d, ev_r2c, ev_pack1, ev_pre_c2c, ev_c2c, ev_pack2, ev_pre_d2h, ev_d2h;
    std::map<std::string, real> measurements;
    std::optional<hpx::cuda::experimental::enable_user_polling> polling;
    std::optional<hpx::collectives::channel_communicator> channel;
    hpx::chrono::high_resolution_timer t = hpx::chrono::high_resolution_timer();

    void set_device() const { HPXFFT_CUDA_CHECK(cudaSetDevice(device)); }

    hpx::future<void> stream_future(cudaStream_t s) const
    {
        return hpx::cuda::experimental::detail::get_future_with_event(s, device);
    }

    // Exchange of one phase. rows[d] (d != this locality) holds the block for locality d and is sent; `unpack(src,
    // block, stream)` enqueues the kernel that moves the block received from locality `src` to its place and runs on a
    // stream of its own, so the unpacking of one block overlaps the transfer of the others. Returns when all blocks
    // are unpacked. `pack_done` is ready once the rows were written (they must not be serialized before).
    using unpack_fn = std::function<void(std::size_t, const double2 *, cudaStream_t)>;

    void exchange_p2p(
        const std::size_t phase, std::vector<comm_row_t> &rows, hpx::future<void> pack_done, const unpack_fn &unpack)
    {
        const std::size_t L = num_localities, me = this_locality;
        std::vector<hpx::future<void>> unpacked;
        // post the receives first: they do not depend on the packing
        for (std::size_t k = 1; k < L; ++k)
        {
            const std::size_t src = (me + L - k) % L;
            unpacked.push_back(
                hpx::collectives::get<comm_row_t>(
                    *channel, hpx::collectives::that_site_arg(src), hpx::collectives::tag_arg(phase))
                    .then(
                        [this, src, &unpack](hpx::future<comm_row_t> &&f)
                        {
                            comm_row_t row = f.get();
                            set_device();
                            cudaStream_t s = recv_streams[src].get();
                            // HPX allocates the received row on a device of its choice: a row on another device is
                            // copied over (peer to peer) first
                            cudaPointerAttributes attr;
                            HPXFFT_CUDA_CHECK(cudaPointerGetAttributes(&attr, thrust::raw_pointer_cast(row.data())));
                            std::optional<hpxfft::util::device_buffer<double2>> local;
                            const double2 *block = as_double2(row);
                            if (attr.type == cudaMemoryTypeDevice && attr.device != device)
                            {
                                local.emplace(row.size() / 2, s);
                                HPXFFT_CUDA_CHECK(cudaMemcpyPeerAsync(
                                    local->data(), device, block, attr.device, row.size() * sizeof(double), s));
                                block = local->data();
                            }
                            unpack(src, block, s);
                            // the row (and the copy) stay alive until the kernel is done
                            return stream_future(s).then(
                                [row = std::move(row), local = std::move(local)](hpx::future<void> &&done) mutable
                                { done.get(); });
                        }));
        }
        pack_done.get();
        std::vector<hpx::future<void>> sends;
        for (std::size_t k = 1; k < L; ++k)
        {
            const std::size_t dst = (me + k) % L;
            sends.push_back(hpx::collectives::set(
                *channel,
                hpx::collectives::that_site_arg(dst),
                std::move(rows[dst]),
                hpx::collectives::tag_arg(phase)));
        }
        hpx::wait_all(unpacked);
        hpx::wait_all(sends);
        for (auto &f : unpacked)
        {
            f.get();
        }
        for (auto &f : sends)
        {
            f.get();
        }
    }

    // all_to_all of HPX: all rows (the one for this locality included) in one call, unpacked when all have arrived
    void exchange_all_to_all(
        const std::size_t phase, std::vector<comm_row_t> &rows, hpx::future<void> pack_done, const unpack_fn &unpack)
    {
        pack_done.get();
        std::vector<comm_row_t> received =
            hpx::collectives::all_to_all(
                basename.c_str(),
                std::move(rows),
                hpx::collectives::num_sites_arg(num_localities),
                hpx::collectives::this_site_arg(this_locality),
                hpx::collectives::generation_arg(phase + 1),
                hpx::collectives::root_site_arg(0),
                hpx::collectives::pairwise_threshold_arg(0))
                .get();
        set_device();
        std::vector<hpx::future<void>> unpacked;
        for (std::size_t src = 0; src < num_localities; ++src)
        {
            cudaStream_t s = recv_streams[src].get();
            unpack(src, as_double2(received[src]), s);
            unpacked.push_back(stream_future(s));
        }
        hpx::wait_all(unpacked);
        for (auto &f : unpacked)
        {
            f.get();
        }
    }

    void exchange(
        const std::size_t phase, std::vector<comm_row_t> &rows, hpx::future<void> pack_done, const unpack_fn &unpack)
    {
        if (all_to_all)
        {
            exchange_all_to_all(phase, rows, std::move(pack_done), unpack);
        }
        else
        {
            exchange_p2p(phase, rows, std::move(pack_done), unpack);
        }
    }
};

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

hpxfft::real hpxfft::fft2D::distributed::loop_gpu::get_measurement(const std::string &name) const
{
    return hpxfft::util::get_measurement(impl_->measurements, name);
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
    hpxfft::util::check_comm_flag(COMM_FLAG, { "p2p", "all_to_all" }, "the 2D GPU loop");
    const std::string basename_prefix = hpxfft::util::unique_basename_prefix("hpxfft/2d_gpu/");
    m.host_values = std::move(values_vec);
    hpxfft::util::check_equal_local_shape({ m.host_values.n_row(), m.host_values.n_col() });
    m.this_locality = hpx::get_locality_id();
    m.num_localities = hpx::get_num_localities(hpx::launch::sync);
    m.n_x_local = m.host_values.n_row();
    m.dim_c_x = m.n_x_local * m.num_localities;
    m.dim_c_y = m.host_values.n_col() / 2;
    m.dim_r_y = hpxfft::util::real_length(m.dim_c_y, ny, "ny");
    if (m.dim_c_y < m.num_localities)
    {
        throw std::invalid_argument(
            "Number of complex values in y (ny / 2 + 1) is smaller than the number of localities");
    }
    m.all_to_all = COMM_FLAG == "all_to_all";
    if (m.all_to_all && m.num_localities < 3)
    {
        // below three sites HPX routes all_to_all through a root: every row would pass through one GPU
        throw std::invalid_argument("the 2D GPU loop supports all_to_all only for at least three localities (use p2p)");
    }
    m.y_offsets = hpxfft::util::block_offsets(m.dim_c_y, m.num_localities);
    m.n_y_local = m.y_offsets[m.this_locality + 1] - m.y_offsets[m.this_locality];
    // GPU resources of a previous initialize first
    m.fft_r2c = hpxfft::util::cufft_adapter::r2c_many();
    m.fft_c2c = hpxfft::util::cufft_adapter::c2c_many();
    m.work_area = hpxfft::util::device_buffer<char>();
    m.d_values = hpxfft::util::device_buffer<double2>();
    m.d_trans = hpxfft::util::device_buffer<double2>();
    m.recv_streams.clear();
    m.channel.reset();
    m.device = select_device(device);
    m.set_device();
    m.stream = hpxfft::util::cuda_stream(true);
    for (std::size_t i = 0; i < m.num_localities; ++i)
    {
        m.recv_streams.emplace_back(true);
    }
    m.ev_start = hpxfft::util::cuda_event(true);
    m.ev_h2d = hpxfft::util::cuda_event(true);
    m.ev_r2c = hpxfft::util::cuda_event(true);
    m.ev_pack1 = hpxfft::util::cuda_event(true);
    m.ev_pre_c2c = hpxfft::util::cuda_event(true);
    m.ev_c2c = hpxfft::util::cuda_event(true);
    m.ev_pack2 = hpxfft::util::cuda_event(true);
    m.ev_pre_d2h = hpxfft::util::cuda_event(true);
    m.ev_d2h = hpxfft::util::cuda_event(true);
    if (!m.polling)
    {
        // futures of CUDA events need the polling loop
        m.polling.emplace();
    }
    // plans
    hpx::chrono::high_resolution_timer timer;
    // r2c in y-direction on the padded rows, in place
    m.fft_r2c.plan(static_cast<int>(m.dim_r_y),
                   static_cast<int>(m.n_x_local),
                   1,
                   static_cast<int>(2 * m.dim_c_y),
                   1,
                   static_cast<int>(m.dim_c_y),
                   m.stream.get());
    // c2c in x-direction on the contiguous rows of the transposed matrix
    m.fft_c2c.plan(static_cast<int>(m.dim_c_x),
                   static_cast<int>(m.n_y_local),
                   1,
                   static_cast<int>(m.dim_c_x),
                   hpxfft::util::cufft_adapter::direction::forward,
                   m.stream.get());
    const std::size_t work_bytes = std::max(m.fft_r2c.work_size(), m.fft_c2c.work_size());
    if (work_bytes > 0)
    {
        m.work_area = hpxfft::util::device_buffer<char>(work_bytes, m.stream.get());
        m.fft_r2c.set_work_area(m.work_area.data());
        m.fft_c2c.set_work_area(m.work_area.data());
    }
    m.d_values = hpxfft::util::device_buffer<double2>(m.n_x_local * m.dim_c_y, m.stream.get());
    m.d_trans = hpxfft::util::device_buffer<double2>(m.n_y_local * m.dim_c_x, m.stream.get());
    HPXFFT_CUDA_CHECK(cudaStreamSynchronize(m.stream.get()));
    m.measurements["plan"] = timer.elapsed();
    m.measurements["plan_flops"] = m.fft_r2c.flops() + m.fft_c2c.flops();
    // communicator: one channel communicator for the p2p exchange (the all_to_all of HPX creates its own by name)
    m.basename = basename_prefix + "0";
    if (!m.all_to_all)
    {
        m.channel.emplace(hpx::collectives::create_channel_communicator(
            hpx::launch::sync,
            m.basename.c_str(),
            hpx::collectives::num_sites_arg(m.num_localities),
            hpx::collectives::this_site_arg(m.this_locality)));
    }
    m.ready = true;
    m.initialized = true;
}

hpxfft::fft2D::distributed::loop_gpu::vector_2d hpxfft::fft2D::distributed::loop_gpu::fft_2d_r2c()
{
    impl &m = *impl_;
    hpxfft::util::begin_transform(m.ready, "fft_2d_r2c of the 2D GPU loop");
    namespace gpu = hpxfft::util::gpu;
    const std::size_t L = m.num_localities, me = m.this_locality;
    const std::size_t nxl = m.n_x_local, nyl = m.n_y_local, dcx = m.dim_c_x, dcy = m.dim_c_y;
    const std::size_t x_offset_me = me * nxl;
    m.set_device();
    cudaStream_t s = m.stream.get();
    auto *z_values = reinterpret_cast<cufftDoubleComplex *>(m.d_values.data());
    auto *z_trans = reinterpret_cast<cufftDoubleComplex *>(m.d_trans.data());
    const auto start_total = m.t.now();

    // ---- first dimension: H2D, r2c, pack
    m.ev_start.record(s);
    HPXFFT_CUDA_CHECK(cudaMemcpyAsync(
        m.d_values.data(), m.host_values.data(), m.host_values.size() * sizeof(real), cudaMemcpyHostToDevice, s));
    m.ev_h2d.record(s);
    m.fft_r2c.execute(reinterpret_cast<double *>(m.d_values.data()), z_values);
    m.ev_r2c.record(s);
    // rows for the other localities: block j holds the y columns [y_offsets[j], y_offsets[j + 1]) of every local row
    std::vector<comm_row_t> rows(L);
    for (std::size_t j = 0; j < L; ++j)
    {
        const std::size_t count = m.y_offsets[j + 1] - m.y_offsets[j];
        if (j != me || m.all_to_all)
        {
            rows[j] = make_row(nxl * count);
            gpu::copy_block(m.d_values.data() + m.y_offsets[j], dcy, as_double2(rows[j]), count, nxl, count, s);
        }
    }
    if (!m.all_to_all)
    {
        // the block of this locality does not leave the GPU: transpose it from the result of the r2c directly
        gpu::transpose_complex(
            m.d_values.data() + m.y_offsets[me], dcy, m.d_trans.data() + x_offset_me, dcx, nxl, nyl, s);
    }
    m.ev_pack1.record(s);
    const auto start_first_comm = m.t.now();
    // blocks arrive as (n_x_local x y_count of this locality) from locality src: transpose into columns of x block src
    m.exchange(0,
               rows,
               m.stream_future(s),
               [&m, nxl, nyl, dcx](const std::size_t src, const double2 *block, cudaStream_t stream)
               { gpu::transpose_complex(block, nyl, m.d_trans.data() + src * nxl, dcx, nxl, nyl, stream); });
    const auto stop_first_comm = m.t.now();

    // ---- second dimension: c2c along x on the contiguous rows
    m.ev_pre_c2c.record(s);
    m.fft_c2c.execute(z_trans, z_trans);
    m.ev_c2c.record(s);
    double start_second_comm = 0.0, stop_second_comm = 0.0;
    vector_2d result;
    if (transposed_out_)
    {
        m.ev_pack2.record(s);
        m.ev_pre_d2h.record(s);
        m.host_trans = vector_2d(nyl, 2 * dcx, vector_2d::uninitialized);
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(
            m.host_trans.data(), m.d_trans.data(), m.host_trans.size() * sizeof(real), cudaMemcpyDeviceToHost, s));
        m.ev_d2h.record(s);
        m.stream_future(s).get();
        result = std::move(m.host_trans);
    }
    else
    {
        // blocks of x: block j holds the x columns [j * n_x_local, (j + 1) * n_x_local) of every row of this locality
        std::vector<comm_row_t> rows2(L);
        for (std::size_t j = 0; j < L; ++j)
        {
            if (j != me || m.all_to_all)
            {
                rows2[j] = make_row(nyl * nxl);
                gpu::copy_block(m.d_trans.data() + j * nxl, dcx, as_double2(rows2[j]), nxl, nyl, nxl, s);
            }
        }
        if (!m.all_to_all)
        {
            gpu::transpose_complex(
                m.d_trans.data() + x_offset_me, dcx, m.d_values.data() + m.y_offsets[me], dcy, nyl, nxl, s);
        }
        m.ev_pack2.record(s);
        start_second_comm = m.t.now();
        // block from locality src: (y_count of src) x n_x_local; transposed into the columns of y block src of the rows
        m.exchange(
            1,
            rows2,
            m.stream_future(s),
            [&m, nxl, dcy](const std::size_t src, const double2 *block, cudaStream_t stream)
            {
                const std::size_t count = m.y_offsets[src + 1] - m.y_offsets[src];
                gpu::transpose_complex(block, nxl, m.d_values.data() + m.y_offsets[src], dcy, count, nxl, stream);
            });
        stop_second_comm = m.t.now();
        m.ev_pre_d2h.record(s);
        result = vector_2d(nxl, 2 * dcy, vector_2d::uninitialized);
        HPXFFT_CUDA_CHECK(
            cudaMemcpyAsync(result.data(), m.d_values.data(), result.size() * sizeof(real), cudaMemcpyDeviceToHost, s));
        m.ev_d2h.record(s);
        m.stream_future(s).get();
    }
    const auto stop_total = m.t.now();
    using ev = hpxfft::util::cuda_event;
    m.measurements["h2d"] = ev::elapsed(m.ev_start, m.ev_h2d);
    m.measurements["first_fftw"] = ev::elapsed(m.ev_h2d, m.ev_r2c);
    m.measurements["first_split"] = ev::elapsed(m.ev_r2c, m.ev_pack1);
    m.measurements["first_comm"] = stop_first_comm - start_first_comm;
    m.measurements["first_trans"] = 0.0;
    m.measurements["second_fftw"] = ev::elapsed(m.ev_pre_c2c, m.ev_c2c);
    m.measurements["second_split"] = transposed_out_ ? 0.0 : ev::elapsed(m.ev_c2c, m.ev_pack2);
    m.measurements["second_comm"] = transposed_out_ ? 0.0 : stop_second_comm - start_second_comm;
    m.measurements["second_trans"] = 0.0;
    m.measurements["d2h"] = ev::elapsed(m.ev_pre_d2h, m.ev_d2h);
    m.measurements["total"] = stop_total - start_total;
    return result;
}

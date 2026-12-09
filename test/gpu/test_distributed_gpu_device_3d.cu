// Device-resident API of the 3D distributed GPU classes (fft_3d_r2c_device of slab_gpu and pencil_gpu, --dim=slab |
// pencil): one case per process invocation on several localities (see run_gpu_localities.sh), selected by --mode, as
// in test_distributed_gpu_device.cu (2D). Every locality fills its input block (layout()) in a device buffer of its
// own, transforms it and checks its output block against a naive DFT (or the host API). Prints one PASS or FAIL line
// per locality.
//   equal        the device API gives the same bits as the host API (null stream: the internal stream)
//   inplace      the result is in the caller buffer (bitwise the host API); the shape-only initialize allocates the
//                scratch and the work area only (the default memory pool, and plain allocations from the free memory
//                of the device unless the GPU is shared), a transform allocates nothing in the pool, not even
//                temporarily (its high-water mark), and repeated transforms nothing at all
//   stream       a stream of the caller: a kernel before the transform writes the input, one after it adds 1 + 1i
//                to every output value (both ordered by the stream only; unlike a scaling the addition does not
//                commute with the transform)
//   reuse        the buffer is freed (asynchronously on an unrelated stream) right after the future, then more
//                transforms on a new buffer with the same object (the exchange epochs; the pencil has two exchanges
//                with an epoch each), the transposed setting alternating between them
//   null_stream  nullptr stream while the legacy default stream is held: the internal stream does not wait for it
//   wrong_device / capacity / managed / misaligned (8 bytes past a cudaMalloc base) / per_thread_stream
//                (cudaStreamPerThread)   rejected with std::invalid_argument (--expect_what in the message) on every
//                locality; mailbox: the object then refuses transforms until a new initialize, p2p / all_to_all: it
//                stays usable
//   fail_after   --fail_locality fails after its exchanges finished (test hook): its peers complete the transform and
//                end the next one with its error (mailbox: failure markers sent after finish) in bounded time
//   reject_shape a shape that leaves a locality without a block (slab: fewer y rows than localities, pencil: fewer
//                z frequencies than localities per direction): the shape-only initialize rejects it with
//                std::invalid_argument (--expect_what) on every locality
//   reject_one   only --fail_locality rejects its buffer (too small): its peers end their transform with an error
//                naming it (mailbox: failure markers) in bounded time; then all initialize again
#include "../../core/include/hpxfft/3D/distributed/loop_gpu.hpp"
#include "../../core/include/hpxfft/util/adapter_cufft.hpp"
#include "../../core/include/hpxfft/util/blocks.hpp"
#include "../../core/include/hpxfft/util/fault_injection.hpp"
#include "../common/reference_dft.hpp"
#include "device_memory.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <hpx/hpx_init.hpp>
#include <hpx/modules/program_options.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace
{
constexpr double kPad = 1.0e6;
// the case cannot run on this machine: the process exits with 4 (the launcher and ctest: skipped)
bool skipped = false;

__global__ void copy_kernel(const double *in, double *out, std::size_t n)
{
    const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
    if (i < n)
    {
        out[i] = in[i];
    }
}

__global__ void add_kernel(double *data, std::size_t n, double value)
{
    const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
    if (i < n)
    {
        data[i] += value;
    }
}

// waits until *flag is set or about `seconds` have passed
__global__ void spin_kernel(volatile int *flag, double seconds)
{
    const long long start = clock64();
    int rate_khz = 1410000;  // A100 boost clock (a bound only)
    const long long limit = static_cast<long long>(seconds * rate_khz * 1000.0);
    while (*flag == 0 && clock64() - start < limit)
    {
    }
}

unsigned blocks_of(std::size_t n) { return static_cast<unsigned>((n + 255) / 256); }

void check(cudaError_t e, const char *what)
{
    if (e != cudaSuccess)
    {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

// the input block of this locality: in_n0 x in_n1 padded rows (the padding holds kPad, which the transform must ignore)
std::vector<double> input_block(const hpxfft::util::local_layout &l, std::size_t nz)
{
    std::vector<double> v(l.in_rows * l.in_row_len);
    for (std::size_t i = 0; i < l.in_n0; ++i)
    {
        for (std::size_t j = 0; j < l.in_n1; ++j)
        {
            double *row = v.data() + (i * l.in_n1 + j) * l.in_row_len;
            for (std::size_t k = 0; k < l.in_row_len; ++k)
            {
                row[k] = k < nz ? reference::input_value(l.in_offset + i, l.in_offset1 + j, k) : kPad;
            }
        }
    }
    return v;
}

// cudaMemcpy from pageable memory may return before the data has arrived, and the transform runs on a non-blocking
// stream: wait for the copy
void upload(double *d, const std::vector<double> &in)
{
    check(cudaMemcpy(d, in.data(), in.size() * sizeof(double), cudaMemcpyHostToDevice), "upload");
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

// a device buffer of `doubles` doubles holding the input block
double *make_buffer(const hpxfft::util::local_layout &l, std::size_t nz, std::size_t doubles)
{
    double *d = nullptr;
    check(cudaMalloc(&d, doubles * sizeof(double)), "cudaMalloc");
    upload(d, input_block(l, nz));
    return d;
}

std::size_t output_doubles(const hpxfft::util::local_layout &l) { return 2 * l.out_n0 * l.out_n1 * l.out_n2; }

// a device buffer of `doubles` doubles holding the input block, from the memory pool on `stream`
double *make_buffer_on(const hpxfft::util::local_layout &l, std::size_t n, std::size_t doubles, cudaStream_t stream)
{
    double *d = nullptr;
    check(cudaMallocAsync(&d, doubles * sizeof(double), stream), "cudaMallocAsync");
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    upload(d, input_block(l, n));
    return d;
}

// the output block of the buffer
std::vector<double> output_of(const hpxfft::util::local_layout &l, const double *d)
{
    std::vector<double> out(output_doubles(l));
    check(cudaMemcpy(out.data(), d, out.size() * sizeof(double), cudaMemcpyDeviceToHost), "download");
    return out;
}

// largest error of the output block against the reference (times `factor`, plus `offset` + `offset` i), relative to
// the largest value; the
// output indices are (x, y, z) or, transposed, (y, z, x)
double max_error(const hpxfft::util::local_layout &l,
                 const std::vector<double> &out,
                 reference::rfft3 &ref,
                 double factor = 1.0,
                 double offset = 0.0)
{
    double scale = 0.0;
    for (const auto &c : ref.v)
    {
        scale = std::max(scale, std::abs(c));
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < l.out_n0; ++i)
    {
        for (std::size_t j = 0; j < l.out_n1; ++j)
        {
            for (std::size_t k = 0; k < l.out_n2; ++k)
            {
                const std::size_t a = l.out_offset + i, b = l.out_offset1 + j, c = l.out_offset2 + k;
                const reference::cplx e =
                    factor * (l.transposed ? ref.at(c, a, b) : ref.at(a, b, c)) + reference::cplx(offset, offset);
                const std::size_t at = 2 * ((i * l.out_n1 + j) * l.out_n2 + k);
                worst = std::max(worst, std::abs(reference::cplx(out[at], out[at + 1]) - e));
            }
        }
    }
    return worst / scale;
}

// the layout the class must report, from the decomposition (and its getters of the transposed blocks)
template <typename F>
void check_layout(const F &f,
                  const hpxfft::util::local_layout &l,
                  std::size_t nx,
                  std::size_t ny,
                  std::size_t nz,
                  bool transposed)
{
    const std::size_t me = hpx::get_locality_id(), nl = hpx::get_num_localities(hpx::launch::sync);
    const std::size_t dcz = nz / 2 + 1;
    hpxfft::util::local_layout e;
    e.in_row_len = 2 * dcz;
    e.transposed = transposed;
    if constexpr (std::is_same_v<F, hpxfft::fft3D::distributed::pencil_gpu>)
    {
        const std::size_t q = static_cast<std::size_t>(std::sqrt(double(nl)) + 0.5), px = me / q, py = me % q;
        const std::size_t xl = nx / q, yl = ny / q;
        const auto zo = hpxfft::util::block_offsets(dcz, q);
        const std::size_t zl = zo[py + 1] - zo[py];
        e.in_n0 = xl;
        e.in_n1 = yl;
        e.in_offset = px * xl;
        e.in_offset1 = py * yl;
        if (transposed)
        {
            e.out_n0 = yl;
            e.out_n1 = zl;
            e.out_n2 = nx;
            e.out_offset = px * yl;
            e.out_offset1 = zo[py];
        }
        else
        {
            e.out_n0 = xl;
            e.out_n1 = yl;
            e.out_n2 = dcz;
            e.out_offset = e.in_offset;
            e.out_offset1 = e.in_offset1;
        }
        if (f.local_y_count() != yl || f.local_y_offset() != px * yl || f.local_z_count() != zl
            || f.local_z_offset() != zo[py])
        {
            throw std::runtime_error("wrong getters of the transposed blocks");
        }
    }
    else
    {
        const std::size_t xl = nx / nl;
        const auto yo = hpxfft::util::block_offsets(ny, nl);
        e.in_n0 = xl;
        e.in_n1 = ny;
        e.in_offset = me * xl;
        if (transposed)
        {
            e.out_n0 = yo[me + 1] - yo[me];
            e.out_n1 = dcz;
            e.out_n2 = nx;
            e.out_offset = yo[me];
        }
        else
        {
            e.out_n0 = xl;
            e.out_n1 = ny;
            e.out_n2 = dcz;
            e.out_offset = e.in_offset;
        }
        if (f.local_y_count() != yo[me + 1] - yo[me] || f.local_y_offset() != yo[me])
        {
            throw std::runtime_error("wrong getters of the transposed block");
        }
    }
    e.in_rows = e.in_n0 * e.in_n1;
    e.buffer_doubles = std::max(e.in_rows * e.in_row_len, 2 * e.out_n0 * e.out_n1 * e.out_n2);
    if constexpr (std::is_same_v<F, hpxfft::fft3D::distributed::pencil_gpu>)
    {
        // the x pencils (the transposed block) pass through the buffer also for the natural output
        e.buffer_doubles = std::max(e.buffer_doubles, 2 * f.local_y_count() * f.local_z_count() * nx);
    }
    if (l.in_rows != e.in_rows || l.in_row_len != e.in_row_len || l.in_n0 != e.in_n0 || l.in_n1 != e.in_n1
        || l.in_offset != e.in_offset || l.in_offset1 != e.in_offset1 || l.out_n0 != e.out_n0 || l.out_n1 != e.out_n1
        || l.out_n2 != e.out_n2 || l.out_offset != e.out_offset || l.out_offset1 != e.out_offset1
        || l.out_offset2 != 0 || l.transposed != e.transposed || l.buffer_doubles != e.buffer_doubles)
    {
        throw std::runtime_error("wrong layout");
    }
}

// The state of `f` after a call that this locality rejected (std::invalid_argument): with the mailbox exchange the
// rejection failed the transform (the peers were told), the object refuses further transforms until a new initialize;
// with p2p and all_to_all nothing was sent and the object stays usable. Either way a transform then gives the right
// result. Appends to `what`.
template <typename F>
bool usable_after_rejection(F &f,
                            const hpxfft::util::local_layout &l,
                            reference::rfft3 &ref,
                            hpx::program_options::variables_map &vm,
                            int device,
                            std::string &what)
{
    const std::size_t nx = vm["nx"].as<std::size_t>(), ny = vm["ny"].as<std::size_t>(), nz = vm["nz"].as<std::size_t>();
    const std::string run = vm["run"].as<std::string>();
    double *d = make_buffer(l, nz, l.buffer_doubles);
    if (run == "mailbox")
    {
        bool refused = false;
        try
        {
            f.fft_3d_r2c_device(d, l.buffer_doubles).get();
        }
        catch (const std::logic_error &e)
        {
            refused = std::string(e.what()).find("initialize again") != std::string::npos;
        }
        what += refused ? " then refused" : " then not refused";
        if (!refused)
        {
            check(cudaFree(d), "cudaFree");
            return false;
        }
        // a new initialize of the same object (collective)
        f.set_transposed_output(l.transposed);
        f.initialize(nx, ny, nz, run, "estimate", device);
        upload(d, input_block(l, nz));
        what += ", initialized again";
    }
    f.fft_3d_r2c_device(d, l.buffer_doubles).get();
    const double err = max_error(l, output_of(l, d), ref);
    check(cudaFree(d), "cudaFree");
    what += " then max_rel_err=" + std::to_string(err);
    return err < 1e-10;
}

template <typename F>
std::string run_case(hpx::program_options::variables_map &vm, bool &ok)
{
    const std::size_t nx = vm["nx"].as<std::size_t>(), ny = vm["ny"].as<std::size_t>(), nz = vm["nz"].as<std::size_t>();
    const std::string run = vm["run"].as<std::string>();
    const std::string mode = vm["mode"].as<std::string>();
    const bool transposed = vm["transposed"].as<bool>();
    const std::string expect_what = vm["expect_what"].as<std::string>();
    const std::size_t me = hpx::get_locality_id();
    std::string what;
    int ndev = 0;
    check(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
    const int device = static_cast<int>(me % ndev);
    check(cudaSetDevice(device), "cudaSetDevice");
    if (mode == "reject_shape")
    {
        // a shape that leaves a locality without a block: the shape-only initialize rejects it on every locality
        // before any exchange is set up
        F g;
        try
        {
            g.initialize(nx, ny, nz, run, "estimate", device);
            what = "not rejected";
        }
        catch (const std::invalid_argument &e)
        {
            what = std::string("rejected: ") + e.what();
            ok = what.find(expect_what) != std::string::npos;
        }
        return what;
    }
    // inplace runs a large size and compares against the host API instead (the naive DFT would take too long)
    reference::rfft3 ref = mode == "inplace" ? reference::rfft3(1, 1, 2) : reference::rfft3(nx, ny, nz);
    bool gpu_shared = false;
    device_memory::state before_init;
    if (mode == "inplace")
    {
        gpu_shared = device_memory::gpu_shared("hpxfft_test/gpu_shared");
        // a first object of the same shape loads cuFFT and the kernels of its plans: not counted below
        {
            F warm;
            warm.set_transposed_output(transposed);
            warm.initialize(nx, ny, nz, run, "estimate", device);
        }
        before_init = device_memory::now();
    }
    F f;
    f.set_transposed_output(transposed);
    f.initialize(nx, ny, nz, run, "estimate", device);
    const hpxfft::util::local_layout l = f.layout();
    check_layout(f, l, nx, ny, nz, transposed);
    if (mode == "equal" || mode == "null_stream")
    {
        double *d = make_buffer(l, nz, l.buffer_doubles);
        // null_stream: the legacy default stream is held by a kernel until the transform is done (at most about 10 s);
        // a kernel, not a host function (CUDA runs the host functions of all streams on one thread)
        int *release = nullptr;
        check(cudaHostAlloc(&release, sizeof(int), cudaHostAllocMapped), "cudaHostAlloc");
        *release = 0;
        if (mode == "null_stream")
        {
            // a first transform loads the kernels (lazy loading of a module waits for running kernels)
            f.fft_3d_r2c_device(d, l.buffer_doubles).get();
            upload(d, input_block(l, nz));
            int *flag = nullptr;
            check(cudaHostGetDevicePointer(&flag, release, 0), "cudaHostGetDevicePointer");
            spin_kernel<<<1, 1, 0, cudaStreamLegacy>>>(flag, 10.0);
            check(cudaGetLastError(), "spin_kernel");
        }
        const auto start = std::chrono::steady_clock::now();
        f.fft_3d_r2c_device(d, l.buffer_doubles).get();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        *reinterpret_cast<volatile int *>(release) = 1;
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        check(cudaFreeHost(release), "cudaFreeHost");
        const std::vector<double> out = output_of(l, d);
        check(cudaFree(d), "cudaFree");
        const double err = max_error(l, out, ref);
        what = "max_rel_err=" + std::to_string(err);
        ok = err < 1e-10;
        if (mode == "null_stream")
        {
            what += " seconds=" + std::to_string(seconds);
            ok = ok && seconds < 5.0;
        }
        else
        {
            // the host API on the same data: the same bits
            F h;
            h.set_transposed_output(transposed);
            typename F::vector_3d v(l.in_n0, l.in_n1, l.in_row_len);
            const std::vector<double> in = input_block(l, nz);
            std::copy(in.begin(), in.end(), v.data());
            h.initialize(std::move(v), run, "estimate", nz, device);
            const typename F::vector_3d host_out = h.fft_3d_r2c();
            const bool same = host_out.size() == out.size()
                              && std::memcmp(host_out.data(), out.data(), out.size() * sizeof(double)) == 0;
            what += same ? " bitwise equal to the host API" : " differs from the host API";
            ok = ok && same;
        }
    }
    else if (mode == "inplace")
    {
        // The class allocates its device buffers (work area, scratch, the data buffer of the host API) with
        // cudaMallocAsync from the default pool. The shape-only initialize allocates the scratch buffer and the work
        // area of the plans there (sizes from layout() and the plans) and nothing else of note (plain allocations,
        // from the free memory of the device: only if no other locality shares the GPU); the host initialize also a
        // data buffer. A transform allocates nothing in the pool, not even for a while (the high-water mark), and repeated
        // transforms nothing else (the rows come from the pool of HPX).
        const device_memory::state after_init = device_memory::now();
        const long long pool_init = static_cast<long long>(after_init.used - before_init.used);
        const long long plain_init = device_memory::plain_growth(before_init, after_init);
        const long long field = static_cast<long long>(l.in_rows * l.in_row_len * sizeof(double));
        // slab: the exchanged block (y_local, z, x); pencil: the y pencils (x_local, z_local, y)
        long long scratch = 0;
        if constexpr (std::is_same_v<F, hpxfft::fft3D::distributed::pencil_gpu>)
        {
            scratch = static_cast<long long>(l.in_n0 * f.local_z_count() * ny * 2 * sizeof(double));
        }
        else
        {
            scratch = static_cast<long long>(f.local_y_count() * (nz / 2 + 1) * nx * 2 * sizeof(double));
        }
        const std::vector<double> in = input_block(l, nz);
        double *d = make_buffer(l, nz, l.buffer_doubles);
        device_memory::reset_high();
        const std::uint64_t used_before = device_memory::now().used;
        f.fft_3d_r2c_device(d, l.buffer_doubles).get();
        const std::vector<double> first = output_of(l, d);
        const device_memory::state after_first = device_memory::now();
        upload(d, in);
        f.fft_3d_r2c_device(d, l.buffer_doubles).get();
        const std::vector<double> second = output_of(l, d);
        const device_memory::state after_second = device_memory::now();
        const long long peak = static_cast<long long>(device_memory::high() - used_before);
        check(cudaFree(d), "cudaFree");
        // the host API on the same data: the same bits (the result is in the buffer)
        long long host_init = 0;
        bool same = false;
        {
            F h;
            h.set_transposed_output(transposed);
            typename F::vector_3d v(l.in_n0, l.in_n1, l.in_row_len);
            std::copy(in.begin(), in.end(), v.data());
            const std::uint64_t before = device_memory::now().used;
            h.initialize(std::move(v), run, "estimate", nz, device);
            host_init = static_cast<long long>(device_memory::now().used - before);
            const typename F::vector_3d host_out = h.fft_3d_r2c();
            same = host_out.size() == first.size() && second == first
                   && std::memcmp(host_out.data(), first.data(), first.size() * sizeof(double)) == 0;
        }
        // the work area of the cuFFT plans of the class: the same plans, made here for their size
        long long work = 0;
        {
            namespace cufft = hpxfft::util::cufft_adapter;
            const auto i = [](std::size_t v) { return static_cast<int>(v); };
            const std::size_t dcz = nz / 2 + 1, xl = l.in_n0;
            cufft::r2c_many fz;
            fz.plan(i(nz), i(l.in_rows), 1, i(2 * dcz), 1, i(dcz), nullptr);
            cufft::c2c_many fy, fx;
            if constexpr (std::is_same_v<F, hpxfft::fft3D::distributed::pencil_gpu>)
            {
                const std::size_t yl = l.in_n1, zl = f.local_z_count();
                fy.plan(i(ny), i(xl * zl), 1, i(ny), cufft::direction::forward, nullptr);
                fx.plan(i(nx), i(yl * zl), 1, i(nx), cufft::direction::forward, nullptr);
            }
            else
            {
                fy.plan(i(ny), i(dcz), i(dcz), 1, cufft::direction::forward, nullptr);
                fx.plan(i(nx), i(f.local_y_count() * dcz), 1, i(nx), cufft::direction::forward, nullptr);
            }
            work = static_cast<long long>(std::max({ fz.work_size(), fy.work_size(), fx.work_size() }));
        }
        const long long growth = device_memory::plain_growth(after_first, after_second);
        what = std::string(same ? "bitwise equal to the host API" : "differs from the host API")
               + " field=" + std::to_string(field) + " scratch=" + std::to_string(scratch)
               + " work=" + std::to_string(work)
               + " pool_init=" + std::to_string(pool_init) + " host_init=" + std::to_string(host_init)
               + " plain_init=" + std::to_string(plain_init) + " peak=" + std::to_string(peak)
               + " pool=" + std::to_string(after_first.used) + "/" + std::to_string(after_second.used)
               + " growth=" + std::to_string(growth);
        ok = same && pool_init >= scratch + work && pool_init < scratch + work + (1 << 20)
             && host_init >= pool_init + field
             && peak < field / 2 && after_second.used == after_first.used;
        if (gpu_shared)
        {
            // the free memory of the device counts the allocations of the other locality too
            what += " (GPU shared: free memory not checked)";
        }
        else
        {
            ok = ok && plain_init < field / 2 && growth < (2 << 20);
        }
    }
    else if (mode == "stream")
    {
        cudaStream_t cs;
        check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "cudaStreamCreate");
        double *d = nullptr, *staging = nullptr;
        check(cudaMalloc(&d, l.buffer_doubles * sizeof(double)), "cudaMalloc");
        const std::vector<double> in = input_block(l, nz);
        check(cudaMalloc(&staging, in.size() * sizeof(double)), "cudaMalloc");
        upload(staging, in);
        check(cudaMemset(d, 0, l.buffer_doubles * sizeof(double)), "cudaMemset");
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        // before the transform on the stream of the caller: a delay, then the kernel that writes the input
        check(cudaLaunchHostFunc(
                  cs, [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); }, nullptr),
              "cudaLaunchHostFunc");
        copy_kernel<<<blocks_of(in.size()), 256, 0, cs>>>(staging, d, in.size());
        check(cudaGetLastError(), "copy_kernel");
        hpx::future<void> done = f.fft_3d_r2c_device(d, l.buffer_doubles, cs);
        // after it: 1 + 1i added to every output value, on the same stream, queued before the transform is done (it
        // does not commute with the transform: run before it, it would change the zero frequency only)
        const std::size_t out_doubles = output_doubles(l);
        add_kernel<<<blocks_of(out_doubles), 256, 0, cs>>>(d, out_doubles, 1.0);
        check(cudaGetLastError(), "add_kernel");
        std::vector<double> out(out_doubles);
        check(cudaMemcpyAsync(out.data(), d, out_doubles * sizeof(double), cudaMemcpyDeviceToHost, cs), "copy");
        check(cudaStreamSynchronize(cs), "cudaStreamSynchronize");
        done.get();
        check(cudaFree(d), "cudaFree");
        check(cudaFree(staging), "cudaFree");
        check(cudaStreamDestroy(cs), "cudaStreamDestroy");
        const double err = max_error(l, out, ref, 1.0, 1.0);
        what = "max_rel_err=" + std::to_string(err);
        ok = err < 1e-10;
    }
    else if (mode == "reuse")
    {
        double worst = 0.0;
        // freed as soon as the future is ready: the result is read with the legacy default stream (not ordered with
        // the streams of the transform) right before
        // the buffers come from the pool on an unrelated stream and go back there with an asynchronous free that waits
        // for nothing: the next buffer of that stream reuses the memory at once, so a transform still using a freed
        // buffer would show in the results (a synchronous cudaFree would wait for it)
        cudaStream_t side;
        check(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking), "cudaStreamCreate");
        double *d = make_buffer_on(l, nz, l.buffer_doubles, side);
        f.fft_3d_r2c_device(d, l.buffer_doubles).get();
        worst = std::max(worst, max_error(l, output_of(l, d), ref));
        check(cudaFreeAsync(d, side), "cudaFreeAsync");
        // a new buffer (with room for either output and to spare), then more transforms on it with the same object,
        // the output transposed or not in turn
        f.set_transposed_output(!transposed);
        const hpxfft::util::local_layout other = f.layout();
        check_layout(f, other, nx, ny, nz, !transposed);
        const std::size_t capacity = std::max(l.buffer_doubles, other.buffer_doubles) + 64;
        d = make_buffer_on(l, nz, capacity, side);
        for (int round = 0; round < 4; ++round)
        {
            const hpxfft::util::local_layout &lr = round % 2 == 0 ? other : l;
            f.set_transposed_output(lr.transposed);
            if (round > 0)
            {
                upload(d, input_block(lr, nz));
            }
            f.fft_3d_r2c_device(d, capacity).get();
            worst = std::max(worst, max_error(lr, output_of(lr, d), ref));
        }
        check(cudaFreeAsync(d, side), "cudaFreeAsync");
        check(cudaStreamSynchronize(side), "cudaStreamSynchronize");
        check(cudaStreamDestroy(side), "cudaStreamDestroy");
        what = "max_rel_err=" + std::to_string(worst);
        ok = worst < 1e-10;
    }
    else if (mode == "wrong_device" || mode == "capacity" || mode == "managed" || mode == "misaligned"
             || mode == "per_thread_stream")
    {
        if (mode == "wrong_device" && ndev < 2)
        {
            what = "skipped: one visible device (HPXFFT_TEST_ALL_GPUS=1 on a node with two GPUs)";
            skipped = true;
        }
        else
        {
            double *d = nullptr;
            std::size_t capacity = l.buffer_doubles;
            if (mode == "managed")
            {
                check(cudaMallocManaged(&d, capacity * sizeof(double)), "cudaMallocManaged");
            }
            else if (mode == "capacity")
            {
                check(cudaMalloc(&d, capacity * sizeof(double)), "cudaMalloc");
                capacity -= 2;
            }
            else if (mode == "misaligned" || mode == "per_thread_stream")
            {
                check(cudaMalloc(&d, (capacity + 2) * sizeof(double)), "cudaMalloc");
            }
            else
            {
                check(cudaSetDevice((device + 1) % ndev), "cudaSetDevice");
                check(cudaMalloc(&d, capacity * sizeof(double)), "cudaMalloc");
                check(cudaSetDevice(device), "cudaSetDevice");
            }
            bool rejected = false;
            try
            {
                // misaligned: 8 bytes past the base of an allocation (aligned for double, not for double2)
                f.fft_3d_r2c_device(mode == "misaligned" ? d + 1 : d,
                                    capacity,
                                    mode == "per_thread_stream" ? cudaStreamPerThread : nullptr)
                    .get();
                what = "not rejected";
            }
            catch (const std::invalid_argument &e)
            {
                what = std::string("rejected: ") + e.what();
                rejected = what.find(expect_what) != std::string::npos;
            }
            check(cudaFree(d), "cudaFree");
            ok = rejected && usable_after_rejection(f, l, ref, vm, device, what);
        }
    }
    else if (mode == "fail_after")
    {
        // locality fail_locality fails after its exchanges finished (test hook): its peers completed this transform
        // and must not wait for it in the next one (mailbox: they throw with its message, in bounded time)
        const bool failing = static_cast<long>(me) == vm["fail_locality"].as<long>();
        double *d = make_buffer(l, nz, l.buffer_doubles);
        if (failing)
        {
            hpxfft::util::testing::inject_failure_after_exchange();
        }
        bool first_ok = false;
        try
        {
            f.fft_3d_r2c_device(d, l.buffer_doubles).get();
            const double err = max_error(l, output_of(l, d), ref);
            what = "first: max_rel_err=" + std::to_string(err);
            first_ok = !failing && err < 1e-10;
        }
        catch (const std::runtime_error &e)
        {
            what = std::string("first: ") + e.what();
            first_ok = failing && what.find("injected failure after the exchange") != std::string::npos;
        }
        upload(d, input_block(l, nz));
        const auto start = std::chrono::steady_clock::now();
        bool second_ok = false;
        try
        {
            f.fft_3d_r2c_device(d, l.buffer_doubles).get();
            what += ", second: no exception";
        }
        catch (const std::logic_error &e)
        {
            // the failed object refuses (std::logic_error, not std::runtime_error)
            what += std::string(", second: ") + e.what();
            second_ok = failing && what.find("initialize again") != std::string::npos;
        }
        catch (const std::runtime_error &e)
        {
            what += std::string(", second: ") + e.what();
            second_ok = !failing && what.find("injected failure after the exchange") != std::string::npos;
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        check(cudaFree(d), "cudaFree");
        what += " seconds=" + std::to_string(seconds);
        ok = first_ok && second_ok && seconds < 60.0;
    }
    else if (mode == "reject_one")
    {
        // only locality fail_locality passes a buffer one complex value too small: it rejects the call, its peers
        // passed their checks and must not wait for its rows (mailbox: they throw with its message, in bounded time;
        // in the pencil also the localities outside its groups; the launcher's timeout ends a hang)
        const bool rejecting = static_cast<long>(me) == vm["fail_locality"].as<long>();
        double *d = make_buffer(l, nz, l.buffer_doubles);
        const auto start = std::chrono::steady_clock::now();
        bool expected = false;
        try
        {
            f.fft_3d_r2c_device(d, rejecting ? l.buffer_doubles - 2 : l.buffer_doubles).get();
            what = "no exception";
        }
        catch (const std::invalid_argument &e)
        {
            what = std::string("rejected: ") + e.what();
            expected = rejecting && what.find(expect_what) != std::string::npos;
        }
        catch (const std::runtime_error &e)
        {
            what = std::string("peer failed: ") + e.what();
            expected = !rejecting && what.find(expect_what) != std::string::npos;
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        check(cudaFree(d), "cudaFree");
        what += " seconds=" + std::to_string(seconds);
        // every object failed: a new initialize makes them usable
        ok = expected && seconds < 60.0 && usable_after_rejection(f, l, ref, vm, device, what);
    }
    else
    {
        throw std::runtime_error("unknown mode " + mode);
    }
    return what;
}

int hpx_main(hpx::program_options::variables_map &vm)
{
    const std::string dim = vm["dim"].as<std::string>();
    const std::size_t me = hpx::get_locality_id();
    bool ok = false;
    std::string what;
    try
    {
        if (dim == "slab")
        {
            what = run_case<hpxfft::fft3D::distributed::slab_gpu>(vm, ok);
        }
        else if (dim == "pencil")
        {
            what = run_case<hpxfft::fft3D::distributed::pencil_gpu>(vm, ok);
        }
        else
        {
            throw std::runtime_error("--dim must be slab or pencil");
        }
    }
    catch (const std::exception &e)
    {
        ok = false;
        what = std::string("exception: ") + e.what();
    }
    std::printf("%s locality %zu gpu3d_device %s %zux%zux%zu run=%s transposed=%d mode=%s %s\n",
                skipped ? "SKIP" : ok ? "PASS" : "FAIL",
                me,
                dim.c_str(),
                vm["nx"].as<std::size_t>(),
                vm["ny"].as<std::size_t>(),
                vm["nz"].as<std::size_t>(),
                vm["run"].as<std::string>().c_str(),
                int(vm["transposed"].as<bool>()),
                vm["mode"].as<std::string>().c_str(),
                what.c_str());
    std::fflush(stdout);
    return hpx::finalize();
}
}  // namespace

int main(int argc, char **argv)
{
    namespace po = hpx::program_options;
    po::options_description desc("test_distributed_gpu_device_3d");
    desc.add_options()("dim", po::value<std::string>()->default_value("slab"), "slab | pencil")(
        "nx", po::value<std::size_t>()->default_value(12), "x")(
        "ny", po::value<std::size_t>()->default_value(13), "y")(
        "nz", po::value<std::size_t>()->default_value(10), "z (real values per row)")(
        "run", po::value<std::string>()->default_value("mailbox"), "mailbox | p2p | all_to_all")(
        "transposed", po::value<bool>()->default_value(false), "transposed output")(
        "mode", po::value<std::string>()->default_value("equal"), "see the head of the file")(
        "expect_what",
        po::value<std::string>()->default_value(""),
        "part of the message of the expected std::invalid_argument")(
        "fail_locality", po::value<long>()->default_value(-1), "the locality that fails (reject_one, fail_after)");
    hpx::init_params p;
    p.desc_cmdline = desc;
    // run hpx_main on every locality
    p.cfg = { "hpx.run_hpx_main!=1" };
    const int rc = hpx::init(hpx_main, argc, argv, p);
    return rc == 0 && skipped ? 4 : rc;
}

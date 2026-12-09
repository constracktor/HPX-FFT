// Device-resident API of the distributed GPU classes (fft_2d_r2c_device of the 2D class): one case per process
// invocation on several localities (see run_gpu_localities.sh), selected by --mode. Every locality fills its input
// block in a device buffer of its own, transforms it and checks its output block against a naive DFT (or the host
// API). Prints one PASS or FAIL line per locality. nvcc: the stream case runs kernels of the caller.
//   equal        the device API gives the same bits as the host API (null stream: the internal stream)
//   inplace      the result is in the caller buffer (bitwise the host API); the shape-only initialize allocates the
//                scratch and the work area only (the default memory pool, and plain allocations from the free memory
//                of the device unless the GPU is shared), a transform allocates nothing in the pool, not even
//                temporarily (its high-water mark), and repeated transforms nothing at all
//   stream       a stream of the caller: a kernel before the transform writes the input, one after it adds 1 + 1i
//                to every output value (both ordered by the stream only; unlike a scaling the addition does not
//                commute with the transform)
//   reuse        the buffer is freed (asynchronously on an unrelated stream) right after the future, a second
//                transform on a new buffer, more transforms on the same object (the exchange epochs)
//   null_stream  nullptr stream while the legacy default stream is held: the internal stream does not wait for it
//   wrong_device / capacity / managed / misaligned (8 bytes past a cudaMalloc base) / per_thread_stream
//                (cudaStreamPerThread)   rejected with std::invalid_argument (--expect_what in the message) on every
//                locality; mailbox: the object then refuses transforms until a new initialize, p2p / all_to_all: it
//                stays usable
//   concurrent   a second transform and an initialize while a transform of the object waits in the exchange
//                (locality 0; locality 1 starts late): std::logic_error, the running transform completes
//   fail_after   --fail_locality fails after its exchanges finished (test hook): its peers complete the transform and
//                end the next one with its error (mailbox: failure markers sent after finish) in bounded time
//   reject_shape a shape that leaves a locality without a block of the output (fewer y frequencies than localities):
//                the shape-only initialize rejects it with std::invalid_argument (--expect_what) on every locality
//   reject_one   only --fail_locality rejects its buffer (too small): its peers end their transform with an error
//                naming it (mailbox: failure markers) in bounded time; then all initialize again
#include "../../core/include/hpxfft/2D/distributed/loop_gpu.hpp"
#include "../../core/include/hpxfft/util/adapter_cufft.hpp"
#include "../../core/include/hpxfft/util/blocks.hpp"
#include "../../core/include/hpxfft/util/fault_injection.hpp"
#include "../common/reference_dft.hpp"
#include "device_memory.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <hpx/hpx_init.hpp>
#include <hpx/include/async.hpp>
#include <hpx/include/threads.hpp>
#include <hpx/modules/program_options.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{
constexpr double kPad = 1.0e6;
// the case cannot run on this machine: the process exits with 4 (the launcher and ctest: skipped)
bool skipped = false;
using loop_gpu = hpxfft::fft2D::distributed::loop_gpu;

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

// the input block of this locality: in_rows padded rows (the padding holds kPad, which the transform must ignore)
std::vector<double> input_block(const hpxfft::util::local_layout &l, std::size_t ny)
{
    std::vector<double> v(l.in_rows * l.in_row_len);
    for (std::size_t i = 0; i < l.in_rows; ++i)
    {
        for (std::size_t j = 0; j < l.in_row_len; ++j)
        {
            v[i * l.in_row_len + j] = j < ny ? reference::input_value(l.in_offset + i, j, 0) : kPad;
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
double *make_buffer(const hpxfft::util::local_layout &l, std::size_t ny, std::size_t doubles)
{
    double *d = nullptr;
    check(cudaMalloc(&d, doubles * sizeof(double)), "cudaMalloc");
    const std::vector<double> in = input_block(l, ny);
    upload(d, in);
    return d;
}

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
    std::vector<double> out(2 * l.out_n0 * l.out_n1 * l.out_n2);
    check(cudaMemcpy(out.data(), d, out.size() * sizeof(double), cudaMemcpyDeviceToHost), "download");
    return out;
}

// largest error of the output block against the reference (times `factor`, plus `offset` + `offset` i), relative to
// the largest value
double max_error(const hpxfft::util::local_layout &l, const std::vector<double> &out, reference::rfft2 &ref,
                 std::size_t nx, double factor = 1.0, double offset = 0.0)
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
            const reference::cplx e =
                factor * (l.transposed ? ref.at(j, l.out_offset + i) : ref.at(l.out_offset + i, j))
                + reference::cplx(offset, offset);
            const std::size_t at = 2 * (i * l.out_n1 + j);
            worst = std::max(worst, std::abs(reference::cplx(out[at], out[at + 1]) - e));
        }
    }
    (void) nx;
    return worst / scale;
}

// The state of `f` after a call that this locality rejected (std::invalid_argument): with the mailbox exchange the
// rejection failed the transform (the peers were told), the object refuses further transforms until a new initialize;
// with p2p and all_to_all nothing was sent and the object stays usable. Either way a transform then gives the right
// result. Appends to `what`.
bool usable_after_rejection(loop_gpu &f,
                            const hpxfft::util::local_layout &l,
                            reference::rfft2 &ref,
                            std::size_t nx,
                            std::size_t ny,
                            const std::string &run,
                            bool transposed,
                            int device,
                            std::string &what)
{
    double *d = make_buffer(l, ny, l.buffer_doubles);
    if (run == "mailbox")
    {
        bool refused = false;
        try
        {
            f.fft_2d_r2c_device(d, l.buffer_doubles).get();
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
        f.set_transposed_output(transposed);
        f.initialize(nx, ny, run, "estimate", device);
        upload(d, input_block(l, ny));
        what += ", initialized again";
    }
    f.fft_2d_r2c_device(d, l.buffer_doubles).get();
    const double err = max_error(l, output_of(l, d), ref, nx);
    check(cudaFree(d), "cudaFree");
    what += " then max_rel_err=" + std::to_string(err);
    return err < 1e-10;
}

// ends the case reject_shape (no object to test after it)
struct shape_checked
{
};

int hpx_main(hpx::program_options::variables_map &vm)
{
    const std::size_t nx = vm["nx"].as<std::size_t>(), ny = vm["ny"].as<std::size_t>();
    const std::string run = vm["run"].as<std::string>();
    const std::string mode = vm["mode"].as<std::string>();
    const bool transposed = vm["transposed"].as<bool>();
    const std::string expect_what = vm["expect_what"].as<std::string>();
    const std::size_t me = hpx::get_locality_id();
    bool ok = true;
    std::string what;
    try
    {
        if (vm["dim"].as<std::string>() != "2d")
        {
            throw std::runtime_error("only --dim=2d is implemented");
        }
        int ndev = 0;
        check(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
        const int device = static_cast<int>(me % ndev);
        check(cudaSetDevice(device), "cudaSetDevice");
        if (mode == "reject_shape")
        {
            // a shape that leaves a locality without a block: the shape-only initialize rejects it on every locality
            // before any exchange is set up
            loop_gpu g;
            try
            {
                g.initialize(nx, ny, run, "estimate", device);
                what = "not rejected: local_y_count=" + std::to_string(g.local_y_count());
                ok = false;
            }
            catch (const std::invalid_argument &e)
            {
                what = std::string("rejected: ") + e.what();
                ok = what.find(expect_what) != std::string::npos;
            }
            throw shape_checked{};
        }
        // inplace runs a large size and compares against the host API instead (the naive DFT would take too long)
        reference::rfft2 ref = mode == "inplace" ? reference::rfft2(1, 2) : reference::rfft2(nx, ny);
        bool gpu_shared = false;
        device_memory::state before_init;
        if (mode == "inplace")
        {
            gpu_shared = device_memory::gpu_shared("hpxfft_test/gpu_shared");
            // a first object of the same shape loads cuFFT and the kernels of its plans: not counted below
            {
                loop_gpu warm;
                warm.set_transposed_output(transposed);
                warm.initialize(nx, ny, run, "estimate", device);
            }
            before_init = device_memory::now();
        }
        loop_gpu f;
        f.set_transposed_output(transposed);
        f.initialize(nx, ny, run, "estimate", device);
        const hpxfft::util::local_layout l = f.layout();
        const std::size_t nl = hpx::get_num_localities(hpx::launch::sync);
        const auto yo = hpxfft::util::block_offsets(ny / 2 + 1, nl);
        if (l.in_rows != nx / nl || l.in_row_len != 2 * (ny / 2 + 1) || l.transposed != transposed
            || l.out_n0 != (transposed ? yo[me + 1] - yo[me] : nx / nl) || l.out_n1 != (transposed ? nx : ny / 2 + 1)
            || l.buffer_doubles < 2 * std::max(l.in_rows * l.in_row_len / 2, l.out_n0 * l.out_n1))
        {
            throw std::runtime_error("wrong layout");
        }
        if (mode == "equal" || mode == "null_stream")
        {
            double *d = make_buffer(l, ny, l.buffer_doubles);
            // null_stream: the legacy default stream is held by a kernel until the transform is done (at most about
            // 10 s); a kernel, not a host function (CUDA runs the host functions of all streams on one thread)
            int *release = nullptr;
            check(cudaHostAlloc(&release, sizeof(int), cudaHostAllocMapped), "cudaHostAlloc");
            *release = 0;
            if (mode == "null_stream")
            {
                // a first transform loads the kernels (lazy loading of a module waits for running kernels)
                f.fft_2d_r2c_device(d, l.buffer_doubles).get();
                upload(d, input_block(l, ny));
                int *flag = nullptr;
                check(cudaHostGetDevicePointer(&flag, release, 0), "cudaHostGetDevicePointer");
                spin_kernel<<<1, 1, 0, cudaStreamLegacy>>>(flag, 10.0);
                check(cudaGetLastError(), "spin_kernel");
            }
            const auto start = std::chrono::steady_clock::now();
            f.fft_2d_r2c_device(d, l.buffer_doubles).get();
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            *reinterpret_cast<volatile int *>(release) = 1;
            check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
            check(cudaFreeHost(release), "cudaFreeHost");
            const std::vector<double> out = output_of(l, d);
            check(cudaFree(d), "cudaFree");
            const double err = max_error(l, out, ref, nx);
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
                loop_gpu h;
                h.set_transposed_output(transposed);
                loop_gpu::vector_2d v(l.in_rows, l.in_row_len);
                const std::vector<double> in = input_block(l, ny);
                std::copy(in.begin(), in.end(), v.data());
                h.initialize(std::move(v), run, "estimate", ny, device);
                const loop_gpu::vector_2d host_out = h.fft_2d_r2c();
                const bool same = host_out.size() == out.size()
                                  && std::memcmp(host_out.data(), out.data(), out.size() * sizeof(double)) == 0;
                what += same ? " bitwise equal to the host API" : " differs from the host API";
                ok = ok && same;
            }
        }
        else if (mode == "inplace")
        {
            // The class allocates its device buffers (work area, scratch, the data buffer of the host API) with
            // cudaMallocAsync from the default pool. The shape-only initialize allocates the scratch buffer and the
            // work area of the plans there (sizes from layout() and the plans) and nothing else of note (plain
            // allocations, from the free memory of the device: only if no other locality shares the GPU); the host
            // initialize also a data buffer. A transform allocates nothing in the pool, not even for a while (the
            // high-water mark), and repeated transforms nothing else (the rows come from the pool of HPX).
            const device_memory::state after_init = device_memory::now();
            const long long pool_init = static_cast<long long>(after_init.used - before_init.used);
            const long long plain_init = device_memory::plain_growth(before_init, after_init);
            const long long field = static_cast<long long>(l.in_rows * l.in_row_len * sizeof(double));
            // the transposed block: local_y_count() x nx complex values
            const long long scratch = static_cast<long long>(f.local_y_count() * nx * 2 * sizeof(double));
            const std::vector<double> in = input_block(l, ny);
            double *d = make_buffer(l, ny, l.buffer_doubles);
            device_memory::reset_high();
            const std::uint64_t used_before = device_memory::now().used;
            f.fft_2d_r2c_device(d, l.buffer_doubles).get();
            const std::vector<double> first = output_of(l, d);
            const device_memory::state after_first = device_memory::now();
            upload(d, in);
            f.fft_2d_r2c_device(d, l.buffer_doubles).get();
            const std::vector<double> second = output_of(l, d);
            const device_memory::state after_second = device_memory::now();
            const long long peak = static_cast<long long>(device_memory::high() - used_before);
            check(cudaFree(d), "cudaFree");
            // the host API on the same data: the same bits (the result is in the buffer)
            long long host_init = 0;
            bool same = false;
            {
                loop_gpu h;
                h.set_transposed_output(transposed);
                loop_gpu::vector_2d v(l.in_rows, l.in_row_len);
                std::copy(in.begin(), in.end(), v.data());
                const std::uint64_t before = device_memory::now().used;
                h.initialize(std::move(v), run, "estimate", ny, device);
                host_init = static_cast<long long>(device_memory::now().used - before);
                const loop_gpu::vector_2d host_out = h.fft_2d_r2c();
                same = host_out.size() == first.size() && second == first
                       && std::memcmp(host_out.data(), first.data(), first.size() * sizeof(double)) == 0;
            }
            // the work area of the cuFFT plans of the class: the same plans, made here for their size
            long long work = 0;
            {
                namespace cufft = hpxfft::util::cufft_adapter;
                const int dcy = static_cast<int>(ny / 2 + 1);
                cufft::r2c_many r2c;
                r2c.plan(static_cast<int>(ny), static_cast<int>(l.in_rows), 1, 2 * dcy, 1, dcy, nullptr);
                cufft::c2c_many c2c;
                c2c.plan(static_cast<int>(nx),
                         static_cast<int>(f.local_y_count()),
                         1,
                         static_cast<int>(nx),
                         cufft::direction::forward,
                         nullptr);
                work = static_cast<long long>(std::max(r2c.work_size(), c2c.work_size()));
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
            const std::vector<double> in = input_block(l, ny);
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
            hpx::future<void> done = f.fft_2d_r2c_device(d, l.buffer_doubles, cs);
            // after it: 1 + 1i added to every output value, on the same stream, queued before the transform is done (it
            // does not commute with the transform: run before it, it would change the zero frequency only)
            const std::size_t out_doubles = 2 * l.out_n0 * l.out_n1;
            add_kernel<<<blocks_of(out_doubles), 256, 0, cs>>>(d, out_doubles, 1.0);
            check(cudaGetLastError(), "add_kernel");
            std::vector<double> out(out_doubles);
            check(cudaMemcpyAsync(out.data(), d, out_doubles * sizeof(double), cudaMemcpyDeviceToHost, cs), "copy");
            check(cudaStreamSynchronize(cs), "cudaStreamSynchronize");
            done.get();
            check(cudaFree(d), "cudaFree");
            check(cudaFree(staging), "cudaFree");
            check(cudaStreamDestroy(cs), "cudaStreamDestroy");
            const double err = max_error(l, out, ref, nx, 1.0, 1.0);
            what = "max_rel_err=" + std::to_string(err);
            ok = err < 1e-10;
        }
        else if (mode == "reuse")
        {
            double worst = 0.0;
            // freed as soon as the future is ready: the result is read with the legacy default stream (not ordered
            // with the streams of the transform) right before
            // the buffers come from the pool on an unrelated stream and go back there with an asynchronous free that
            // waits for nothing: the next buffer of that stream reuses the memory at once, so a transform still using
            // a freed buffer would show in the results (a synchronous cudaFree would wait for it)
            cudaStream_t side;
            check(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking), "cudaStreamCreate");
            double *d = make_buffer_on(l, ny, l.buffer_doubles, side);
            f.fft_2d_r2c_device(d, l.buffer_doubles).get();
            worst = std::max(worst, max_error(l, output_of(l, d), ref, nx));
            check(cudaFreeAsync(d, side), "cudaFreeAsync");
            // a new buffer (with room to spare), then more transforms on it with the same object
            const std::size_t capacity = l.buffer_doubles + 64;
            d = make_buffer_on(l, ny, capacity, side);
            const std::vector<double> in = input_block(l, ny);
            for (int round = 0; round < 4; ++round)
            {
                if (round > 0)
                {
                    upload(d, in);
                }
                f.fft_2d_r2c_device(d, capacity).get();
                worst = std::max(worst, max_error(l, output_of(l, d), ref, nx));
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
                    f.fft_2d_r2c_device(mode == "misaligned" ? d + 1 : d,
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
                ok = rejected;
                if (ok)
                {
                    ok = usable_after_rejection(f, l, ref, nx, ny, run, transposed, device, what);
                }
            }
        }
        else if (mode == "concurrent")
        {
            // locality 0 starts a transform on another HPX thread, locality 1 its own one a second later: meanwhile the
            // transform of locality 0 waits in the exchange. A second transform and an initialize of the same object
            // are rejected there (std::logic_error) and leave the running transform alone, which then completes.
            double *d = make_buffer(l, ny, l.buffer_doubles);
            double *other = make_buffer(l, ny, l.buffer_doubles);
            bool rejections_ok = true;
            if (me == 0)
            {
                hpx::future<hpx::future<void>> running =
                    hpx::async([&f, d, &l] { return f.fft_2d_r2c_device(d, l.buffer_doubles); });
                hpx::this_thread::sleep_for(std::chrono::milliseconds(300));
                auto refused = [&what](auto &&call)
                {
                    try
                    {
                        call();
                        what += " not refused;";
                        return false;
                    }
                    catch (const std::logic_error &e)
                    {
                        what += std::string(" refused: ") + e.what() + ";";
                        return std::string(e.what()).find("another transform") != std::string::npos;
                    }
                };
                rejections_ok = refused([&] { f.fft_2d_r2c_device(other, l.buffer_doubles).get(); });
                rejections_ok = refused([&] { f.initialize(nx, ny, run, "estimate", device); }) && rejections_ok;
                running.get().get();
            }
            else
            {
                hpx::this_thread::sleep_for(std::chrono::seconds(1));
                f.fft_2d_r2c_device(d, l.buffer_doubles).get();
            }
            const double err = max_error(l, output_of(l, d), ref, nx);
            check(cudaFree(d), "cudaFree");
            check(cudaFree(other), "cudaFree");
            what += " max_rel_err=" + std::to_string(err);
            ok = rejections_ok && err < 1e-10;
        }
        else if (mode == "fail_after")
        {
            // locality fail_locality fails after its exchanges finished (test hook): its peers completed this transform
            // and must not wait for it in the next one (mailbox: they throw with its message, in bounded time)
            const bool failing = static_cast<long>(me) == vm["fail_locality"].as<long>();
            double *d = make_buffer(l, ny, l.buffer_doubles);
            if (failing)
            {
                hpxfft::util::testing::inject_failure_after_exchange();
            }
            bool first_ok = false;
            try
            {
                f.fft_2d_r2c_device(d, l.buffer_doubles).get();
                const double err = max_error(l, output_of(l, d), ref, nx);
                what = "first: max_rel_err=" + std::to_string(err);
                first_ok = !failing && err < 1e-10;
            }
            catch (const std::runtime_error &e)
            {
                what = std::string("first: ") + e.what();
                first_ok = failing && what.find("injected failure after the exchange") != std::string::npos;
            }
            upload(d, input_block(l, ny));
            const auto start = std::chrono::steady_clock::now();
            bool second_ok = false;
            try
            {
                f.fft_2d_r2c_device(d, l.buffer_doubles).get();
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
            // passed their checks and must not wait for its rows (mailbox: they throw with its message, in bounded
            // time; the launcher's timeout ends a hang)
            const bool rejecting = static_cast<long>(me) == vm["fail_locality"].as<long>();
            double *d = make_buffer(l, ny, l.buffer_doubles);
            const auto start = std::chrono::steady_clock::now();
            bool expected = false;
            try
            {
                f.fft_2d_r2c_device(d, rejecting ? l.buffer_doubles - 2 : l.buffer_doubles).get();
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
            ok = expected && seconds < 60.0;
            if (ok)
            {
                // every object failed: a new initialize makes them usable
                ok = usable_after_rejection(f, l, ref, nx, ny, run, transposed, device, what);
            }
        }
        else
        {
            throw std::runtime_error("unknown mode " + mode);
        }
    }
    catch (const shape_checked &)
    {
        // reject_shape: ok and what are set
    }
    catch (const std::exception &e)
    {
        ok = false;
        what = std::string("exception: ") + e.what();
    }
    std::printf("%s locality %zu gpu2d_device %zux%zu run=%s transposed=%d mode=%s %s\n",
                skipped ? "SKIP" : ok ? "PASS" : "FAIL",
                me,
                nx,
                ny,
                run.c_str(),
                int(transposed),
                mode.c_str(),
                what.c_str());
    std::fflush(stdout);
    return hpx::finalize();
}
}  // namespace

int main(int argc, char **argv)
{
    namespace po = hpx::program_options;
    po::options_description desc("test_distributed_gpu_device");
    desc.add_options()("dim", po::value<std::string>()->default_value("2d"), "2d")(
        "nx", po::value<std::size_t>()->default_value(8), "rows")(
        "ny", po::value<std::size_t>()->default_value(10), "real values per row")(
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

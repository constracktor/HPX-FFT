#include "../../core/include/hpxfft/util/adapter_cufft.hpp"
#include "../../core/include/hpxfft/util/adapter_fftw.hpp"
#include "../../core/include/hpxfft/util/device_buffer.hpp"
#include "../common/reference_dft.hpp"
#include "common_gpu.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

namespace cufft = hpxfft::util::cufft_adapter;
namespace fftw = hpxfft::util::fftw_adapter;

namespace
{
// relative error of the GPU result against the FFTW adapter result
double rel_error(const std::vector<double> &a, const std::vector<double> &b)
{
    double max_error = 0.0, max_abs = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        max_error = std::max(max_error, std::abs(a[i] - b[i]));
        max_abs = std::max(max_abs, std::abs(b[i]));
    }
    return max_error / std::max(max_abs, 1e-300);
}
}  // namespace

TEST_CASE("cufft batched r2c of padded rows equals the fftw adapter", "[gpu][adapter]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    fftw::cleanup_guard guard;
    cudaStream_t stream;
    HPXFFT_CUDA_CHECK(cudaStreamCreate(&stream));
    // even and odd lengths, power of two and prime factors
    for (const int n : { 6, 10, 16, 31, 64, 90, 126 })
    {
        const int rows = 7, dcy = n / 2 + 1, ld = 2 * dcy;
        std::vector<double> host(rows * ld, 0.0);
        for (int r = 0; r < rows; ++r)
        {
            for (int j = 0; j < n; ++j)
            {
                host[r * ld + j] = reference::input_value(r, j, 3);
            }
        }
        // FFTW reference, row by row in place
        std::vector<double> expected = host;
        fftw::r2c_1d r2c;
        r2c.plan(n, "estimate", expected.data(), reinterpret_cast<fftw_complex *>(expected.data()));
        for (int r = 0; r < rows; ++r)
        {
            r2c.execute(expected.data() + r * ld, reinterpret_cast<fftw_complex *>(expected.data() + r * ld));
        }
        // cuFFT: one batched plan, in place
        cufft::r2c_many plan;
        plan.plan(n, rows, 1, ld, 1, dcy, stream);
        hpxfft::util::device_buffer<char> work(plan.work_size(), stream);
        if (plan.work_size() > 0)
        {
            plan.set_work_area(work.data());
        }
        hpxfft::util::device_buffer<double> d(host.size(), stream);
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(d.data(), host.data(), d.bytes(), cudaMemcpyHostToDevice, stream));
        plan.execute(d.data(), reinterpret_cast<cufftDoubleComplex *>(d.data()));
        std::vector<double> result(host.size());
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(result.data(), d.data(), d.bytes(), cudaMemcpyDeviceToHost, stream));
        HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream));
        INFO("n " << n);
        CHECK(rel_error(result, expected) < 1e-12);
        CHECK(plan.flops() > 0.0);
    }
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST_CASE("cufft strided c2c of the columns equals the fftw adapter", "[gpu][adapter]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    fftw::cleanup_guard guard;
    cudaStream_t stream;
    HPXFFT_CUDA_CHECK(cudaStreamCreate(&stream));
    for (const int nx : { 4, 9, 16, 33, 100 })
    {
        const int cols = 13, ld = cols;
        std::vector<double> host(2 * nx * ld);
        for (std::size_t i = 0; i < host.size(); ++i)
        {
            host[i] = reference::input_value(i, 5, 1);
        }
        // FFTW reference: every column through a contiguous copy
        std::vector<double> expected = host;
        for (int c = 0; c < cols; ++c)
        {
            std::vector<double> column(2 * nx);
            for (int x = 0; x < nx; ++x)
            {
                column[2 * x] = host[2 * (x * ld + c)];
                column[2 * x + 1] = host[2 * (x * ld + c) + 1];
            }
            fftw::c2c_1d plan;
            plan.plan(nx,
                      "estimate",
                      reinterpret_cast<fftw_complex *>(column.data()),
                      reinterpret_cast<fftw_complex *>(column.data()),
                      fftw::direction::forward);
            plan.execute(reinterpret_cast<fftw_complex *>(column.data()),
                         reinterpret_cast<fftw_complex *>(column.data()));
            for (int x = 0; x < nx; ++x)
            {
                expected[2 * (x * ld + c)] = column[2 * x];
                expected[2 * (x * ld + c) + 1] = column[2 * x + 1];
            }
        }
        cufft::c2c_many plan;
        plan.plan(nx, cols, ld, 1, cufft::direction::forward, stream);
        hpxfft::util::device_buffer<char> work(plan.work_size(), stream);
        if (plan.work_size() > 0)
        {
            plan.set_work_area(work.data());
        }
        hpxfft::util::device_buffer<double> d(host.size(), stream);
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(d.data(), host.data(), d.bytes(), cudaMemcpyHostToDevice, stream));
        auto *z = reinterpret_cast<cufftDoubleComplex *>(d.data());
        plan.execute(z, z);
        std::vector<double> result(host.size());
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(result.data(), d.data(), d.bytes(), cudaMemcpyDeviceToHost, stream));
        HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream));
        INFO("nx " << nx);
        CHECK(rel_error(result, expected) < 1e-12);
    }
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST_CASE("cufft plans are movable and report errors", "[gpu][adapter]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    cufft::c2c_many a;
    CHECK_FALSE(a.planned());
    a.plan(8, 4, 1, 8, cufft::direction::forward, nullptr);
    CHECK(a.planned());
    cufft::c2c_many b = std::move(a);
    CHECK(b.planned());
    CHECK_FALSE(a.planned());
    // an invalid size is reported as an exception, not ignored
    cufft::c2c_many c;
    CHECK_THROWS_AS(c.plan(-1, 4, 1, 8, cufft::direction::forward, nullptr), std::runtime_error);
    // a rank other than 1, 2 or 3 is rejected before cuFFT sees it
    const int dims[4] = { 4, 4, 4, 4 };
    cufft::r2c_nd nd;
    CHECK_THROWS_AS(nd.plan(0, dims, nullptr), std::invalid_argument);
    CHECK_THROWS_AS(nd.plan(4, dims, nullptr), std::invalid_argument);
    CHECK_FALSE(nd.planned());
    nd.plan(3, dims, nullptr);
    CHECK(nd.planned());
}

TEST_CASE("cufft strided r2c plan whose embedding exceeds INT_MAX", "[gpu][adapter]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    // n * istride = 2^32 and (n / 2 + 1) * ostride > 2^31: the embedding needs more than an int (planned only, no
    // data)
    const int n = 1 << 16;
    cufft::r2c_many plan;
    CHECK_NOTHROW(plan.plan(n, 1, n, 1, n, 1, nullptr));
    CHECK(plan.planned());
}

namespace
{
// r2c_nd of input_value(x, y, z) on an n0 x n1 x n2 array (rank 1: 1 x 1 x n, rank 2: 1 x n1 x n2) against the naive
// DFT. In place on the padded layout, or out of place from the dense array (cuFFT's default layout).
double r2c_nd_error(const int rank, const int *dims, const bool in_place, cudaStream_t stream)
{
    const std::size_t n0 = rank > 2 ? dims[0] : 1, n1 = rank > 1 ? dims[rank - 2] : 1, n2 = dims[rank - 1];
    const std::size_t dcz = n2 / 2 + 1;
    const std::size_t ld_in = in_place ? 2 * dcz : n2;
    std::vector<double> host(n0 * n1 * ld_in, 0.0);
    for (std::size_t x = 0; x < n0; ++x)
    {
        for (std::size_t y = 0; y < n1; ++y)
        {
            for (std::size_t z = 0; z < n2; ++z)
            {
                host[(x * n1 + y) * ld_in + z] = reference::input_value(x, y, z);
            }
        }
    }
    cufft::r2c_nd plan;
    plan.plan(rank, dims, stream);
    hpxfft::util::device_buffer<char> work(plan.work_size(), stream);
    if (plan.work_size() > 0)
    {
        plan.set_work_area(work.data());
    }
    hpxfft::util::device_buffer<double> d_in(host.size(), stream);
    hpxfft::util::device_buffer<double> d_out(in_place ? 0 : 2 * n0 * n1 * dcz, stream);
    HPXFFT_CUDA_CHECK(cudaMemcpyAsync(d_in.data(), host.data(), d_in.bytes(), cudaMemcpyHostToDevice, stream));
    double *out = in_place ? d_in.data() : d_out.data();
    plan.execute(d_in.data(), reinterpret_cast<cufftDoubleComplex *>(out));
    std::vector<double> result(2 * n0 * n1 * dcz);
    HPXFFT_CUDA_CHECK(
        cudaMemcpyAsync(result.data(), out, result.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream));
    reference::rfft3 ref(n0, n1, n2);
    double max_error = 0.0, scale = 0.0;
    for (std::size_t i = 0; i < n0 * n1 * dcz; ++i)
    {
        max_error = std::max(max_error, std::abs(reference::cplx(result[2 * i], result[2 * i + 1]) - ref.v[i]));
        scale = std::max(scale, std::abs(ref.v[i]));
    }
    return max_error / scale;
}
}  // namespace

TEST_CASE("cufft r2c_nd of rank 1, 2 and 3 equals the naive DFT", "[gpu][adapter]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    cudaStream_t stream;
    HPXFFT_CUDA_CHECK(cudaStreamCreate(&stream));
    {
        // even and odd innermost dimensions
        const std::vector<std::vector<int>> shapes = { { 10 },    { 9 },        { 6, 10 },   { 5, 9 },
                                                       { 7, 15 }, { 4, 6, 10 }, { 3, 5, 7 }, { 2, 3, 9 } };
        for (const auto &dims : shapes)
        {
            for (const bool in_place : { true, false })
            {
                INFO("rank " << dims.size() << " innermost " << dims.back()
                             << (in_place ? " in place" : " out of place"));
                CHECK(r2c_nd_error(static_cast<int>(dims.size()), dims.data(), in_place, stream) < 1e-12);
            }
        }
    }
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST_CASE("cufft r2c_many with input and output strides > 1 equals the naive DFT", "[gpu][adapter]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    cudaStream_t stream;
    HPXFFT_CUDA_CHECK(cudaStreamCreate(&stream));
    // the columns of a row-major real matrix (n rows, cols columns): transform k starts at column k (idist 1) and
    // steps a row (istride cols); out of place into the columns of a padded complex matrix (ostride ocols)
    for (const int n : { 8, 9, 15 })
    {
        const int cols = 6, ocols = cols + 3, dcy = n / 2 + 1;
        std::vector<double> host(n * cols);
        for (int r = 0; r < n; ++r)
        {
            for (int c = 0; c < cols; ++c)
            {
                host[r * cols + c] = reference::input_value(c, r, 7);
            }
        }
        cufft::r2c_many plan;
        plan.plan(n, cols, cols, 1, ocols, 1, stream);
        std::vector<double> result(2 * dcy * ocols, 0.0);
        {
            hpxfft::util::device_buffer<char> work(plan.work_size(), stream);
            if (plan.work_size() > 0)
            {
                plan.set_work_area(work.data());
            }
            hpxfft::util::device_buffer<double> d_in(host.size(), stream), d_out(result.size(), stream);
            HPXFFT_CUDA_CHECK(cudaMemcpyAsync(d_in.data(), host.data(), d_in.bytes(), cudaMemcpyHostToDevice, stream));
            HPXFFT_CUDA_CHECK(cudaMemsetAsync(d_out.data(), 0, d_out.bytes(), stream));
            plan.execute(d_in.data(), reinterpret_cast<cufftDoubleComplex *>(d_out.data()));
            HPXFFT_CUDA_CHECK(
                cudaMemcpyAsync(result.data(), d_out.data(), d_out.bytes(), cudaMemcpyDeviceToHost, stream));
            HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        double max_error = 0.0;
        for (int c = 0; c < cols; ++c)
        {
            std::vector<reference::cplx> column(n);
            for (int r = 0; r < n; ++r)
            {
                column[r] = host[r * cols + c];
            }
            reference::dft_inplace(column, 0, 1, n);
            for (int j = 0; j < dcy; ++j)
            {
                const std::size_t at = 2 * (std::size_t(j) * ocols + c);
                max_error = std::max(max_error, std::abs(reference::cplx(result[at], result[at + 1]) - column[j]));
            }
        }
        // the padding columns are not written
        double padding = 0.0;
        for (int j = 0; j < dcy; ++j)
        {
            for (int c = cols; c < ocols; ++c)
            {
                padding = std::max(padding,
                                   std::abs(result[2 * (j * ocols + c)]) + std::abs(result[2 * (j * ocols + c) + 1]));
            }
        }
        INFO("n " << n);
        CHECK(max_error < 1e-12);
        CHECK(padding == 0.0);
    }
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST_CASE("cufft plans re-bound with set_stream execute on the new stream, also out of place", "[gpu][adapter]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    cudaStream_t planned_on, other;
    HPXFFT_CUDA_CHECK(cudaStreamCreateWithFlags(&planned_on, cudaStreamNonBlocking));
    HPXFFT_CUDA_CHECK(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
    {
        // contiguous rows of n complex values (the c2c of the 2D GPU loop)
        const int n = 48, rows = 5;
        std::vector<double> host(2 * n * rows);
        for (std::size_t i = 0; i < host.size(); ++i)
        {
            host[i] = reference::input_value(i, 2, 9);
        }
        cufft::c2c_many plan;
        CHECK_THROWS_AS(plan.set_stream(other), std::logic_error);
        plan.plan(n, rows, 1, n, cufft::direction::forward, planned_on);
        CHECK(plan.stream() == planned_on);
        plan.set_stream(other);
        CHECK(plan.stream() == other);
        hpxfft::util::device_buffer<char> work(plan.work_size(), other);
        if (plan.work_size() > 0)
        {
            plan.set_work_area(work.data());
        }
        hpxfft::util::device_buffer<double> in_place(host.size(), other), in(host.size(), other),
            out(host.size(), other);
        HPXFFT_CUDA_CHECK(
            cudaMemcpyAsync(in_place.data(), host.data(), in_place.bytes(), cudaMemcpyHostToDevice, other));
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(in.data(), host.data(), in.bytes(), cudaMemcpyHostToDevice, other));
        // once before the streams are held: loads the kernels (out of place, `in` stays as it is)
        plan.execute(reinterpret_cast<cufftDoubleComplex *>(in.data()),
                     reinterpret_cast<cufftDoubleComplex *>(out.data()));
        HPXFFT_CUDA_CHECK(cudaDeviceSynchronize());
        HPXFFT_CUDA_CHECK(cudaMemsetAsync(out.data(), 0, out.bytes(), other));
        HPXFFT_CUDA_CHECK(cudaStreamSynchronize(other));
        // The stream the plan was made for is held by a host function until the results were read (at most 30 s, so
        // that a wrong stream does not hang the test): transforms enqueued there cannot have run by then. The results
        // are read on a third stream ordered after the new one by an event: they hold the transforms only if those
        // ran on the new stream.
        std::atomic<bool> release{ false };
        HPXFFT_CUDA_CHECK(cudaLaunchHostFunc(
            planned_on,
            [](void *flag)
            {
                for (int i = 0; i < 30'000 && !static_cast<std::atomic<bool> *>(flag)->load(); ++i)
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            },
            &release));
        auto *z = reinterpret_cast<cufftDoubleComplex *>(in_place.data());
        plan.execute(z, z);
        plan.execute(reinterpret_cast<cufftDoubleComplex *>(in.data()),
                     reinterpret_cast<cufftDoubleComplex *>(out.data()));
        cudaEvent_t queued;
        HPXFFT_CUDA_CHECK(cudaEventCreateWithFlags(&queued, cudaEventDisableTiming));
        HPXFFT_CUDA_CHECK(cudaEventRecord(queued, other));
        cudaStream_t reader;
        HPXFFT_CUDA_CHECK(cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking));
        HPXFFT_CUDA_CHECK(cudaStreamWaitEvent(reader, queued, 0));
        // page-locked: the copies need no staging
        double *pinned = nullptr;
        HPXFFT_CUDA_CHECK(cudaMallocHost(&pinned, 3 * in.bytes()));
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(pinned, in_place.data(), in_place.bytes(), cudaMemcpyDeviceToHost, reader));
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(pinned + host.size(), in.data(), in.bytes(), cudaMemcpyDeviceToHost, reader));
        HPXFFT_CUDA_CHECK(
            cudaMemcpyAsync(pinned + 2 * host.size(), out.data(), out.bytes(), cudaMemcpyDeviceToHost, reader));
        HPXFFT_CUDA_CHECK(cudaStreamSynchronize(reader));
        // the stream of the plan is still held: nothing of the transforms could run there
        CHECK(cudaStreamQuery(planned_on) == cudaErrorNotReady);
        release.store(true);
        HPXFFT_CUDA_CHECK(cudaStreamSynchronize(planned_on));
        const std::vector<double> r_in_place(pinned, pinned + host.size()),
            r_in(pinned + host.size(), pinned + 2 * host.size()),
            r_out(pinned + 2 * host.size(), pinned + 3 * host.size());
        HPXFFT_CUDA_CHECK(cudaFreeHost(pinned));
        HPXFFT_CUDA_CHECK(cudaStreamDestroy(reader));
        HPXFFT_CUDA_CHECK(cudaEventDestroy(queued));
        // naive DFT of every row
        std::vector<double> expected(host.size());
        for (int r = 0; r < rows; ++r)
        {
            std::vector<reference::cplx> row(n);
            for (int j = 0; j < n; ++j)
            {
                row[j] = reference::cplx(host[2 * (r * n + j)], host[2 * (r * n + j) + 1]);
            }
            reference::dft_inplace(row, 0, 1, n);
            for (int j = 0; j < n; ++j)
            {
                expected[2 * (r * n + j)] = row[j].real();
                expected[2 * (r * n + j) + 1] = row[j].imag();
            }
        }
        CHECK(rel_error(r_in_place, expected) < 1e-12);
        CHECK(rel_error(r_out, expected) < 1e-12);
        if (r_in_place != r_out)
        {
            WARN("out of place and in place c2c are not bit-identical");
        }
        // out of place leaves the input as it was
        CHECK(r_in == host);
    }
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(planned_on));
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(other));
}

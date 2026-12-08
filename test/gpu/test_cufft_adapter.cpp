#include "../../core/include/hpxfft/util/adapter_cufft.hpp"
#include "../../core/include/hpxfft/util/adapter_fftw.hpp"
#include "../../core/include/hpxfft/util/device_buffer.hpp"
#include "../common/reference_dft.hpp"
#include "common_gpu.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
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

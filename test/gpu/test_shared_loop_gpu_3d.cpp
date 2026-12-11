#include "../../core/include/hpxfft/3D/shared/loop_gpu.hpp"
#include "../../core/include/hpxfft/util/cuda_check.hpp"
#include "../common/reference_dft.hpp"
#include "common_gpu.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <hpx/hpx_init.hpp>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <unistd.h>

using hpxfft::fft3D::shared::loop_gpu;
using vector_3d = hpxfft::util::vector_3d<double>;

namespace
{
// set by the entrypoint once all its checks ran: a runtime that fails to start (or an entrypoint that stops early)
// must not let the test pass without them
bool entrypoint_completed = false;

int entrypoint(int, char **)
{
    // even and odd nz (nz / 2 + 1 complex values per row), prime factors, single planes
    const std::size_t shapes[][3] = { { 4, 6, 10 }, { 5, 7, 9 }, { 6, 5, 8 }, { 1, 6, 6 }, { 7, 1, 6 }, { 9, 10, 12 } };
    for (const auto &shape : shapes)
    {
        for (const bool fused : { true, false })
        {
            const std::size_t nx = shape[0], ny = shape[1], nz = shape[2], dcz = nz / 2 + 1;
            vector_3d input(nx, ny, 2 * dcz, 0.0);
            for (std::size_t x = 0; x < nx; ++x)
            {
                for (std::size_t y = 0; y < ny; ++y)
                {
                    for (std::size_t z = 0; z < nz; ++z)
                    {
                        input(x, y, z) = reference::input_value(x, y, z);
                    }
                }
            }
            reference::rfft3 ref(nx, ny, nz);
            loop_gpu fft;
            fft.set_fused_plan(fused);
            fft.initialize(std::move(input), "estimate", nz);
            const vector_3d out = fft.fft_3d_r2c();
            double max_error = 0.0;
            for (std::size_t x = 0; x < nx; ++x)
            {
                for (std::size_t y = 0; y < ny; ++y)
                {
                    for (std::size_t z = 0; z < dcz; ++z)
                    {
                        max_error = std::max(
                            max_error,
                            std::abs(reference::cplx(out(x, y, 2 * z), out(x, y, 2 * z + 1)) - ref.at(x, y, z)));
                    }
                }
            }
            INFO("shape " << nx << "x" << ny << "x" << nz << (fused ? " fused" : " separate plans"));
            CHECK(max_error < 1e-9);
            for (const char *key : { "h2d", "first_fftw", "second_fftw", "third_fftw", "d2h", "total", "plan" })
            {
                CHECK(fft.get_measurement(key) >= 0.0);
            }
            // one transform per initialize
            CHECK_THROWS_AS(fft.fft_3d_r2c(), std::logic_error);
        }
    }
    // overlapping lifetimes: destroying one object must not stop the polling of the CUDA events that another live
    // object waits on (its futures would never become ready)
    {
        std::optional<loop_gpu> first(std::in_place);
        first->initialize(vector_3d(4, 4, 6, 1.0), "estimate", 4);
        loop_gpu second;
        second.initialize(vector_3d(2, 3, 6, 1.0), "estimate", 4);
        first.reset();
        // a constant input of ones: all of it in the zero frequency
        const vector_3d out = second.fft_3d_r2c();
        CHECK(std::abs(out(0, 0, 0) - 24.0) < 1e-12);
        CHECK(std::abs(out(1, 2, 2)) < 1e-12);
    }
    {
        loop_gpu fft;
        CHECK_THROWS_AS(fft.fft_3d_r2c(), std::logic_error);
        CHECK_THROWS_AS(fft.initialize(vector_3d(2, 2, 7, 0.0), "estimate", 4), std::invalid_argument);
        CHECK_THROWS_AS(fft.initialize(vector_3d(2, 2, 8, 0.0), "estimate", 8), std::invalid_argument);
    }
    // an object on another device leaves the current device of the worker thread alone (a later object with device
    // -1 would take it over otherwise); needs at least two devices
    if (int ndev = 0; cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 1)
    {
        int before = -1, current = -1;
        HPXFFT_CUDA_CHECK(cudaGetDevice(&before));
        loop_gpu fft;
        fft.initialize(vector_3d(2, 3, 6, 1.0), "estimate", 4, (before + 1) % ndev);
        HPXFFT_CUDA_CHECK(cudaGetDevice(&current));
        CHECK(current == before);
        // a constant input of ones: all of it in the zero frequency
        const vector_3d out = fft.fft_3d_r2c();
        CHECK(std::abs(out(0, 0, 0) - 24.0) < 1e-12);
        CHECK(std::abs(out(1, 2, 2)) < 1e-12);
        HPXFFT_CUDA_CHECK(cudaGetDevice(&current));
        CHECK(current == before);
    }
    // the plan mode cannot change between initialize and the end of the transform; afterwards it applies from the
    // next initialize on
    {
        loop_gpu fft;
        fft.initialize(vector_3d(2, 3, 6, 1.0), "estimate", 4);
        CHECK_THROWS_AS(fft.set_fused_plan(false), std::logic_error);
        CHECK_NOTHROW(fft.set_fused_plan(true));
        // a constant input of ones: all of it in the zero frequency
        vector_3d out = fft.fft_3d_r2c();
        CHECK(std::abs(out(0, 0, 0) - 24.0) < 1e-12);
        CHECK(std::abs(out(1, 2, 2)) < 1e-12);
        CHECK_NOTHROW(fft.set_fused_plan(false));
        fft.initialize(vector_3d(2, 3, 6, 1.0), "estimate", 4);
        out = fft.fft_3d_r2c();
        CHECK(std::abs(out(0, 0, 0) - 24.0) < 1e-12);
        CHECK(std::abs(out(1, 2, 2)) < 1e-12);
        CHECK(fft.get_measurement("second_fftw") >= 0.0);
    }
    // write_plans_to_file describes the plans that were made, not the mode set after the transform
    {
        const std::string path = std::filesystem::temp_directory_path().string() + "/hpxfft_test_plans_3d_"
                                 + std::to_string(::getpid()) + ".txt";
        std::filesystem::remove(path);
        loop_gpu fft;
        fft.initialize(vector_3d(2, 3, 6, 1.0), "estimate", 4);
        fft.fft_3d_r2c();
        fft.set_fused_plan(false);
        fft.write_plans_to_file(path);
        std::ifstream file(path);
        const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        INFO("plans: " << text);
        CHECK(text.find("cuFFT fused 3D plan") != std::string::npos);
        CHECK(text.find("not planned") == std::string::npos);
        std::filesystem::remove(path);
    }
    // the device resident steps: the same result as the host path, in both plan modes; steps in order; a second
    // transform needs a new upload; the future of download owns the result, the object may be gone before it is ready
    {
        const std::size_t nx = 6, ny = 5, nz = 8, dcz = nz / 2 + 1;
        auto make_input = [&]
        {
            vector_3d input(nx, ny, 2 * dcz, 0.0);
            for (std::size_t x = 0; x < nx; ++x)
            {
                for (std::size_t y = 0; y < ny; ++y)
                {
                    for (std::size_t z = 0; z < nz; ++z)
                    {
                        input(x, y, z) = reference::input_value(x, y, z);
                    }
                }
            }
            return input;
        };
        reference::rfft3 ref(nx, ny, nz);
        auto max_error = [&](const vector_3d &out)
        {
            double e = 0.0;
            for (std::size_t x = 0; x < nx; ++x)
            {
                for (std::size_t y = 0; y < ny; ++y)
                {
                    for (std::size_t z = 0; z < dcz; ++z)
                    {
                        e = std::max(
                            e, std::abs(reference::cplx(out(x, y, 2 * z), out(x, y, 2 * z + 1)) - ref.at(x, y, z)));
                    }
                }
            }
            return e;
        };
        for (const bool fused : { true, false })
        {
            INFO("mode: " << (fused ? "fused" : "separate plans"));
            loop_gpu fft;
            fft.set_fused_plan(fused);
            CHECK_THROWS_AS(fft.upload(), std::logic_error);
            fft.initialize(make_input(), "estimate", nz);
            CHECK_THROWS_AS(fft.fft_3d_r2c_device(), std::logic_error);
            CHECK_THROWS_AS(fft.download(), std::logic_error);
            fft.upload().get();
            fft.fft_3d_r2c_device().get();
            CHECK_THROWS_AS(fft.fft_3d_r2c_device(), std::logic_error);
            // a repeated upload copies the input of initialize again
            fft.upload().get();
            fft.fft_3d_r2c_device().get();
            CHECK(max_error(fft.download().get()) < 1e-9);
            for (const char *key : { "h2d", "first_fftw", "second_fftw", "third_fftw", "d2h", "total" })
            {
                CHECK(fft.get_measurement(key) >= 0.0);
            }
            // one transform per initialize: the host path is closed after download
            CHECK_THROWS_AS(fft.fft_3d_r2c(), std::logic_error);
            CHECK_THROWS_AS(fft.upload(), std::logic_error);
            // and a new initialize opens it again
            fft.initialize(make_input(), "estimate", nz);
            CHECK(max_error(fft.fft_3d_r2c()) < 1e-9);
        }
        std::optional<loop_gpu> fft(std::in_place);
        fft->initialize(make_input(), "estimate", nz);
        fft->upload();
        fft->fft_3d_r2c_device();
        hpx::future<vector_3d> result = fft->download();
        fft.reset();
        CHECK(max_error(result.get()) < 1e-9);
    }
    entrypoint_completed = true;
    return hpx::finalize();
}
}  // namespace

TEST_CASE("shared gpu loop fft 3d r2c produces correct output", "[gpu][shared gpu loop][fft]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    entrypoint_completed = false;
    REQUIRE(hpx::init(&entrypoint, 0, nullptr) == 0);
    REQUIRE(entrypoint_completed);
}

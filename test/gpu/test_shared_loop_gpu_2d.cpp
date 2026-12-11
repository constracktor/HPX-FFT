#include "../../core/include/hpxfft/2D/shared/loop_gpu.hpp"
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

using hpxfft::fft2D::shared::loop_gpu;
using vector_2d = hpxfft::util::vector_2d<double>;

namespace
{
// set by the entrypoint once all its checks ran: a runtime that fails to start (or an entrypoint that stops early)
// must not let the test pass without them
bool entrypoint_completed = false;

vector_2d make_input(std::size_t nx, std::size_t ny)
{
    const std::size_t dcy = ny / 2 + 1;
    vector_2d input(nx, 2 * dcy, 0.0);
    for (std::size_t x = 0; x < nx; ++x)
    {
        for (std::size_t y = 0; y < ny; ++y)
        {
            input(x, y) = reference::input_value(x, y, 0);
        }
    }
    return input;
}

double max_error_vs_reference(const vector_2d &out, std::size_t nx, std::size_t ny)
{
    const std::size_t dcy = ny / 2 + 1;
    reference::rfft2 ref(nx, ny);
    double max_error = 0.0;
    for (std::size_t x = 0; x < nx; ++x)
    {
        for (std::size_t y = 0; y < dcy; ++y)
        {
            max_error = std::max(max_error, std::abs(reference::cplx(out(x, 2 * y), out(x, 2 * y + 1)) - ref.at(x, y)));
        }
    }
    return max_error;
}

int entrypoint(int, char **)
{
    // the 4 x 6 example of the CPU tests: rows of 1 2 3 4 0 0
    {
        vector_2d input(4, 6, 0.0);
        for (std::size_t i = 0; i < 4; ++i)
        {
            input(i, 0) = 1.0;
            input(i, 1) = 2.0;
            input(i, 2) = 3.0;
            input(i, 3) = 4.0;
        }
        loop_gpu fft;
        fft.initialize(std::move(input), "estimate");
        const vector_2d out = fft.fft_2d_r2c();
        // only row 0 of the c2c output is non zero (the input is constant in x)
        CHECK(std::abs(out(0, 0) - 40.0) < 1e-12);
        CHECK(std::abs(out(0, 2) + 8.0) < 1e-12);
        CHECK(std::abs(out(0, 3) - 8.0) < 1e-12);
        CHECK(std::abs(out(0, 4) + 8.0) < 1e-12);
        CHECK(fft.get_measurement("total") >= 0.0);
        CHECK(fft.get_measurement("plan_flops") > 0.0);
    }
    // against the naive DFT
    const std::size_t shapes[][2] = { { 12, 10 }, { 1, 10 }, { 5, 62 }, { 9, 64 }, { 4, 126 }, { 8, 70 }, { 33, 30 } };
    for (const auto &shape : shapes)
    {
        for (const bool fused : { true, false })
        {
            loop_gpu fft;
            fft.set_fused_plan(fused);
            fft.initialize(make_input(shape[0], shape[1]), "estimate", shape[1]);
            const vector_2d out = fft.fft_2d_r2c();
            INFO("nx " << shape[0] << " ny " << shape[1] << (fused ? " fused" : " separate plans"));
            CHECK(max_error_vs_reference(out, shape[0], shape[1]) < 1e-9);
            for (const char *key : { "h2d", "first_fftw", "second_fftw", "d2h", "total", "plan" })
            {
                CHECK(fft.get_measurement(key) >= 0.0);
            }
        }
    }
    // the device resident steps
    {
        loop_gpu fft;
        fft.initialize(make_input(16, 22), "estimate", 22);
        fft.upload().get();
        fft.fft_2d_r2c_device().get();
        const vector_2d out = fft.download().get();
        CHECK(max_error_vs_reference(out, 16, 22) < 1e-9);
    }
    // overlapping lifetimes: destroying one object must not stop the polling of the CUDA events that another live
    // object waits on (its futures would never become ready)
    {
        std::optional<loop_gpu> first(std::in_place);
        first->initialize(make_input(8, 10), "estimate", 10);
        loop_gpu second;
        second.initialize(make_input(12, 10), "estimate", 10);
        first.reset();
        CHECK(max_error_vs_reference(second.fft_2d_r2c(), 12, 10) < 1e-9);
    }
    // nor destroying a moved-from object
    {
        std::optional<loop_gpu> source(std::in_place);
        source->initialize(make_input(9, 14), "estimate", 14);
        loop_gpu moved(std::move(*source));
        source.reset();
        CHECK(max_error_vs_reference(moved.fft_2d_r2c(), 9, 14) < 1e-9);
    }
    // one transform per initialize, steps in order
    {
        loop_gpu fft;
        CHECK_THROWS_AS(fft.fft_2d_r2c(), std::logic_error);
        fft.initialize(make_input(4, 6), "estimate", 6);
        CHECK_THROWS_AS(fft.fft_2d_r2c_device(), std::logic_error);
        fft.fft_2d_r2c();
        CHECK_THROWS_AS(fft.fft_2d_r2c(), std::logic_error);
        // an odd row length cannot be addressed in whole complex values
        CHECK_THROWS_AS(fft.initialize(vector_2d(4, 7, 0.0), "estimate", 4), std::invalid_argument);
    }
    // an object on another device leaves the current device of the worker thread alone (a later object with device
    // -1 would take it over otherwise); needs at least two devices
    if (int ndev = 0; cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 1)
    {
        int before = -1, current = -1;
        HPXFFT_CUDA_CHECK(cudaGetDevice(&before));
        loop_gpu fft;
        fft.initialize(make_input(8, 10), "estimate", 10, (before + 1) % ndev);
        HPXFFT_CUDA_CHECK(cudaGetDevice(&current));
        CHECK(current == before);
        CHECK(max_error_vs_reference(fft.fft_2d_r2c(), 8, 10) < 1e-9);
        HPXFFT_CUDA_CHECK(cudaGetDevice(&current));
        CHECK(current == before);
    }
    // odd numbers of real values per row (ny / 2 + 1 complex values, one more padding value)
    {
        const std::size_t odd[][2] = { { 7, 9 }, { 6, 15 }, { 10, 33 }, { 4, 3 } };
        for (const auto &shape : odd)
        {
            for (const bool fused : { true, false })
            {
                loop_gpu fft;
                fft.set_fused_plan(fused);
                fft.initialize(make_input(shape[0], shape[1]), "estimate", shape[1]);
                INFO("odd ny: nx " << shape[0] << " ny " << shape[1] << (fused ? " fused" : " separate plans"));
                CHECK(max_error_vs_reference(fft.fft_2d_r2c(), shape[0], shape[1]) < 1e-9);
            }
        }
    }
    // one object initialized again: after a transform with another shape, and before the transform of a pending
    // initialize (the second one replaces it)
    {
        loop_gpu fft;
        fft.initialize(make_input(12, 10), "estimate", 10);
        CHECK(max_error_vs_reference(fft.fft_2d_r2c(), 12, 10) < 1e-9);
        fft.initialize(make_input(9, 15), "estimate", 15);
        CHECK(max_error_vs_reference(fft.fft_2d_r2c(), 9, 15) < 1e-9);
        fft.initialize(make_input(4, 6), "estimate", 6);
        fft.initialize(make_input(16, 22), "estimate", 22);
        CHECK(max_error_vs_reference(fft.fft_2d_r2c(), 16, 22) < 1e-9);
        CHECK(fft.get_measurement("total") >= 0.0);
    }
    // an explicit device (the current one): same result, the current device stays
    {
        int current = -1, after = -1;
        HPXFFT_CUDA_CHECK(cudaGetDevice(&current));
        loop_gpu fft;
        fft.initialize(make_input(8, 14), "estimate", 14, current);
        CHECK(max_error_vs_reference(fft.fft_2d_r2c(), 8, 14) < 1e-9);
        HPXFFT_CUDA_CHECK(cudaGetDevice(&after));
        CHECK(after == current);
    }
    // write_plans_to_file: the plans of the mode they were made in
    {
        const std::string path = std::filesystem::temp_directory_path().string() + "/hpxfft_test_plans_"
                                 + std::to_string(::getpid()) + ".txt";
        std::filesystem::remove(path);
        for (const bool fused : { true, false })
        {
            loop_gpu fft;
            fft.set_fused_plan(fused);
            fft.initialize(make_input(8, 10), "estimate", 10);
            fft.write_plans_to_file(path);
        }
        std::ifstream file(path);
        const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        INFO("plans: " << text);
        CHECK(text.find("cuFFT fused 2D plan") != std::string::npos);
        CHECK(text.find("D2Z rank 2 plan: 8 x 10") != std::string::npos);
        CHECK(text.find("cuFFT r2c plan of the rows") != std::string::npos);
        CHECK(text.find("cuFFT c2c plan of the columns") != std::string::npos);
        CHECK(text.find("not planned") == std::string::npos);
        std::filesystem::remove(path);
        loop_gpu fft;
        CHECK_THROWS_AS(fft.write_plans_to_file("/nonexistent_hpxfft_dir/plans.txt"), std::runtime_error);
    }
    // the transform is in place: a second fft_2d_r2c_device needs a new upload (which copies the input again)
    {
        loop_gpu fft;
        fft.initialize(make_input(6, 10), "estimate", 10);
        fft.upload().get();
        fft.fft_2d_r2c_device().get();
        CHECK_THROWS_AS(fft.fft_2d_r2c_device(), std::logic_error);
        fft.upload().get();
        fft.fft_2d_r2c_device().get();
        CHECK(max_error_vs_reference(fft.download().get(), 6, 10) < 1e-9);
    }
    // the plan mode cannot change between initialize and the end of the transform; afterwards it applies from the
    // next initialize on
    {
        loop_gpu fft;
        fft.initialize(make_input(8, 10), "estimate", 10);
        CHECK_THROWS_AS(fft.set_fused_plan(false), std::logic_error);
        CHECK_NOTHROW(fft.set_fused_plan(true));
        CHECK(max_error_vs_reference(fft.fft_2d_r2c(), 8, 10) < 1e-9);
        CHECK_NOTHROW(fft.set_fused_plan(false));
        fft.initialize(make_input(8, 10), "estimate", 10);
        CHECK(max_error_vs_reference(fft.fft_2d_r2c(), 8, 10) < 1e-9);
        CHECK(fft.get_measurement("second_fftw") >= 0.0);
    }
    // the future of download owns the result: the object may be destroyed before it is ready
    {
        std::optional<loop_gpu> fft(std::in_place);
        fft->initialize(make_input(64, 62), "estimate", 62);
        fft->upload();
        fft->fft_2d_r2c_device();
        hpx::future<vector_2d> result = fft->download();
        fft.reset();
        CHECK(max_error_vs_reference(result.get(), 64, 62) < 1e-9);
    }
    entrypoint_completed = true;
    return hpx::finalize();
}
}  // namespace

TEST_CASE("shared gpu loop fft 2d r2c produces correct output", "[gpu][shared gpu loop][fft]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    entrypoint_completed = false;
    REQUIRE(hpx::init(&entrypoint, 0, nullptr) == 0);
    REQUIRE(entrypoint_completed);
}

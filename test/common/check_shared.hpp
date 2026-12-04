#pragma once
// Checks of the shared 2D and 3D variants against the naive DFT reference over edge shapes (small sizes only).
#include "../../core/include/hpxfft/util/strided_columns.hpp"
#include "../../core/include/hpxfft/util/vector_2d.hpp"
#include "../../core/include/hpxfft/util/vector_3d.hpp"
#include "reference_dft.hpp"
#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace check
{
using hpxfft::util::column_strategy;

// 2D: nx rows of ny real values. The columns are transformed in blocks of 32: ny / 2 + 1 = 6, 32 (one block), 33
// (block and tail), 64 (two blocks), 36 and 66 columns.
inline const std::vector<std::pair<std::size_t, std::size_t>> &shapes_2d()
{
    static const std::vector<std::pair<std::size_t, std::size_t>> shapes = {
        { 12, 10 }, { 1, 10 }, { 5, 62 }, { 9, 64 }, { 4, 126 }, { 8, 70 }, { 6, 130 }
    };
    return shapes;
}

// run(input, plan_flag, ny, strategy) transforms the nx x (2 * (ny / 2 + 1)) input and returns the result
template <typename Run>
void against_reference_2d(Run &&run)
{
    for (const auto &[nx, ny] : shapes_2d())
    {
        const std::size_t dcy = ny / 2 + 1;
        reference::rfft2 ref(nx, ny);
        for (const std::string flag : { "estimate", "measure" })
        {
            for (const column_strategy strategy : { column_strategy::strided, column_strategy::tiled })
            {
                hpxfft::util::vector_2d<double> input(nx, 2 * dcy, 0.0);
                for (std::size_t x = 0; x < nx; ++x)
                {
                    for (std::size_t y = 0; y < ny; ++y)
                    {
                        input(x, y) = reference::input_value(x, y, 0);
                    }
                }
                auto out = run(std::move(input), flag, ny, strategy);
                double max_error = 0.0;
                for (std::size_t x = 0; x < nx; ++x)
                {
                    for (std::size_t y = 0; y < dcy; ++y)
                    {
                        max_error = std::max(
                            max_error, std::abs(reference::cplx(out(x, 2 * y), out(x, 2 * y + 1)) - ref.at(x, y)));
                    }
                }
                INFO("nx " << nx << " ny " << ny << " " << flag
                           << (strategy == column_strategy::tiled ? " transposes" : " strided"));
                CHECK(max_error < 1e-9);
            }
        }
    }
}

// The automatic strategy transposes for columns longer than the L2 cache (more than 32768 complex values) and must give
// the same result as the strided strategy.
template <typename Run>
void automatic_matches_strided_2d(Run &&run)
{
    const std::size_t nx = 40'000, ny = 6, n_col = 8;
    auto make_input = [&]()
    {
        hpxfft::util::vector_2d<double> input(nx, n_col, 0.0);
        for (std::size_t x = 0; x < nx; ++x)
        {
            for (std::size_t y = 0; y < ny; ++y)
            {
                input(x, y) = reference::input_value(x, y, 0);
            }
        }
        return input;
    };
    const auto automatic = run(make_input(), "estimate", ny, column_strategy::automatic);
    const auto strided = run(make_input(), "estimate", ny, column_strategy::strided);
    double max_error = 0.0, max_abs = 0.0;
    for (std::size_t x = 0; x < nx; ++x)
    {
        for (std::size_t y = 0; y < n_col; ++y)
        {
            max_error = std::max(max_error, std::abs(automatic(x, y) - strided(x, y)));
            max_abs = std::max(max_abs, std::abs(strided(x, y)));
        }
    }
    CHECK(max_error < 1e-9 * max_abs);
}

// Number of memory mappings of the process (0 without /proc/self/maps). HPX maps every thread stack with a guard page,
// so the mappings follow the number of thread stacks; vm.max_map_count limits them (65530 by default).
inline std::size_t count_mappings()
{
    std::ifstream maps("/proc/self/maps");
    std::size_t lines = 0;
    for (std::string line; std::getline(maps, line);)
    {
        ++lines;
    }
    return lines;
}

// The transposing strategy with many columns (20000 rows of the transposed matrix) must not hold a thread stack per
// row of the transposed matrix while the transform runs: at 65536^2 such stacks exceeded vm.max_map_count, HPX failed
// to allocate thread stacks and the transform hung. The number of mappings is sampled during the transform and must
// stay well below the two per row that a stack per row takes (40000); a stack per tile of 8 rows takes 5000. Columns of
// 256 values make the tasks long enough for the stacks to pile up (with 8 values the per-row continuations of the
// former opt finished too fast to show them).
template <typename Run>
void few_stacks_2d(Run &&run)
{
    const std::size_t nx = 256, dcy = 20'000, ny = 2 * (dcy - 1);
    auto make_input = [&]()
    {
        hpxfft::util::vector_2d<double> input(nx, 2 * dcy, 0.0);
        for (std::size_t x = 0; x < nx; ++x)
        {
            for (std::size_t y = 0; y < ny; ++y)
            {
                input(x, y) = reference::input_value(x, y, 0);
            }
        }
        return input;
    };
    const auto strided = run(make_input(), "estimate", ny, column_strategy::strided);
    auto input = make_input();
    const std::size_t before = count_mappings();
    std::atomic<bool> done{ false };
    std::size_t peak = before;
    std::thread sampler(
        [&]
        {
            while (!done.load())
            {
                peak = std::max(peak, count_mappings());
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
    const auto tiled = run(std::move(input), "estimate", ny, column_strategy::tiled);
    done.store(true);
    sampler.join();
    INFO("mappings before " << before << ", peak " << peak);
    CHECK(peak < before + dcy / 2);
    double max_error = 0.0, max_abs = 0.0;
    for (std::size_t x = 0; x < nx; ++x)
    {
        for (std::size_t y = 0; y < 2 * dcy; ++y)
        {
            max_error = std::max(max_error, std::abs(tiled(x, y) - strided(x, y)));
            max_abs = std::max(max_abs, std::abs(strided(x, y)));
        }
    }
    CHECK(max_error < 1e-9 * max_abs);
}

// 3D: nx x ny x nz real values; the shapes include slices with one row and rows of 4 to 12 values
inline const std::vector<std::vector<std::size_t>> &shapes_3d()
{
    static const std::vector<std::vector<std::size_t>> shapes = {
        { 3, 5, 4 }, { 1, 4, 6 }, { 6, 4, 10 }, { 5, 7, 6 }, { 4, 9, 12 }
    };
    return shapes;
}

// run(input, plan_flag, nz) transforms the nx x ny x (2 * (nz / 2 + 1)) input and returns the result
template <typename Run>
void against_reference_3d(Run &&run)
{
    for (const auto &shape : shapes_3d())
    {
        const std::size_t nx = shape[0], ny = shape[1], nz = shape[2];
        const std::size_t dcz = nz / 2 + 1;
        reference::rfft3 ref(nx, ny, nz);
        for (const std::string flag : { "estimate", "measure" })
        {
            hpxfft::util::vector_3d<double> input(nx, ny, 2 * dcz, 0.0);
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
            auto out = run(std::move(input), flag, nz);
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
            INFO("nx " << nx << " ny " << ny << " nz " << nz << " " << flag);
            CHECK(max_error < 1e-9);
        }
    }
}
}  // namespace check

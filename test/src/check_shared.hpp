#pragma once
// Checks of the shared 2D and 3D variants against the naive DFT reference over edge shapes (small sizes only).
#include "../../core/include/hpxfft/util/strided_columns.hpp"
#include "../../core/include/hpxfft/util/vector_2d.hpp"
#include "../../core/include/hpxfft/util/vector_3d.hpp"
#include "reference_dft.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <string>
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

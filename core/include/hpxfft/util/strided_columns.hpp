#pragma once
#ifndef hpxfft_util_strided_columns_H_INCLUDED
#define hpxfft_util_strided_columns_H_INCLUDED

#include "adapter_fftw.hpp"
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace hpxfft::util
{
// How the columns of a 2D shared transform are done: strided in place (no extra memory), or through transposes into a
// second array. automatic picks strided plans unless one column (n_row complex values) exceeds the L2 cache, where
// the strided gather and scatter lose to transposes (measured on buran: 2D 65536^2 with 32 threads takes 5.2 s
// strided and 3.4 s tiled, 32768^2 takes 0.40 s strided and 0.79 s tiled).
enum class column_strategy { automatic, strided, tiled };

// Number of adjacent columns that one task transforms with a single strided plan. FFTW gathers them into a small
// buffer, transforms them and scatters them back: a run of this many complex values per row is read at a time.
inline constexpr std::size_t column_block = 32;

// A column of more than this many bytes does not fit into the L2 cache of the target machines (512 KiB).
inline constexpr std::size_t column_cache_bytes = 512 * 1024;

// true if the columns of n_row complex values are transformed through transposes with this strategy
inline bool use_transposes(const column_strategy strategy, const std::size_t n_row)
{
    return strategy == column_strategy::tiled
           || (strategy == column_strategy::automatic && n_row * sizeof(fftw_complex) > column_cache_bytes);
}

// column_strategy from its name (automatic, strided or tiled); throws std::invalid_argument for other names
inline column_strategy parse_column_strategy(const std::string &name)
{
    if (name == "automatic")
    {
        return column_strategy::automatic;
    }
    if (name == "strided")
    {
        return column_strategy::strided;
    }
    if (name == "tiled")
    {
        return column_strategy::tiled;
    }
    throw std::invalid_argument("unknown column strategy " + name + " (automatic, strided or tiled)");
}

// Throws std::invalid_argument if a row of n_col doubles cannot be addressed in whole complex values (odd n_col) or if
// the strides exceed what FFTW supports (it doubles them internally, so they must stay below INT_MAX / 2).
void check_strided_shape_2d(std::size_t n_row, std::size_t n_col, const char *what);

// In place c2c transforms of all columns of a row-major matrix of n_row rows and n_col complex values per row, in
// blocks of column_block adjacent columns (the last block holds the remaining ones). One execute call transforms one
// block, so blocks can run as independent tasks.
struct strided_columns
{
  public:
    // Plans on the matrix `scratch` of the same shape and alignment as the data (FFTW planning with measure or higher
    // overwrites the array it plans with); the plans can be executed on any array with this layout.
    void plan(std::size_t n_row, std::size_t n_col, const std::string &plan_flag, fftw_complex *scratch);

    std::size_t blocks() const { return (n_col_ + column_block - 1) / column_block; }

    // transforms the columns of block `block` of the matrix that starts at `data`
    void execute(fftw_complex *data, const std::size_t block);

    // flops of the transforms of all columns
    double flops();

    // prints the plans (the plan of the last, narrower block only if it exists)
    void print_plans(FILE *stream);

  private:
    std::size_t n_row_ = 0, n_col_ = 0;
    // plan of column_block columns (or of all columns if there are fewer) and of the remaining columns (unplanned if
    // there are none)
    hpxfft::util::fftw_adapter::c2c_many full_;
    hpxfft::util::fftw_adapter::c2c_many tail_;
};
}  // namespace hpxfft::util
#endif  // hpxfft_util_strided_columns_H_INCLUDED

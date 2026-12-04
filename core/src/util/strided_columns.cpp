#include "../../include/hpxfft/util/strided_columns.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

void hpxfft::util::check_strided_shape_2d(const std::size_t n_row, const std::size_t n_col, const char *what)
{
    if (n_col % 2 != 0)
    {
        // the strided plans address the rows in whole complex values
        throw std::invalid_argument(std::string("the row length (n_col) of ") + what + " must be even");
    }
    constexpr std::size_t max_stride = std::numeric_limits<int>::max() / 2;
    if (n_row > max_stride || n_col / 2 > max_stride)
    {
        throw std::invalid_argument(std::string(what) + " supports dimensions up to INT_MAX / 2");
    }
}

void hpxfft::util::strided_columns::plan(
    const std::size_t n_row, const std::size_t n_col, const std::string &plan_flag, fftw_complex *scratch)
{
    n_row_ = n_row;
    n_col_ = n_col;
    const std::size_t block = std::min(column_block, n_col);
    const std::size_t tail = n_col % column_block;
    full_ = fftw_adapter::c2c_many();
    full_.plan(static_cast<int>(n_row),
               static_cast<int>(block),
               static_cast<int>(n_col),
               1,
               plan_flag,
               scratch,
               scratch,
               fftw_adapter::direction::forward);
    tail_ = fftw_adapter::c2c_many();
    if (tail > 0 && n_col > column_block)
    {
        tail_.plan(static_cast<int>(n_row),
                   static_cast<int>(tail),
                   static_cast<int>(n_col),
                   1,
                   plan_flag,
                   scratch,
                   scratch,
                   fftw_adapter::direction::forward);
    }
}

void hpxfft::util::strided_columns::execute(fftw_complex *data, const std::size_t block)
{
    const std::size_t first = block * column_block;
    // the last block holds the remaining columns, unless all columns fit into one block
    const bool full_block = first + column_block <= n_col_ || n_col_ <= column_block;
    auto &adapter = full_block ? full_ : tail_;
    adapter.execute(data + first, data + first);
}

double hpxfft::util::strided_columns::flops()
{
    double add, mul, fma;
    full_.flops(&add, &mul, &fma);
    if (n_col_ <= column_block)
    {
        return add + mul + fma;
    }
    double total = (n_col_ / column_block) * (add + mul + fma);
    if (n_col_ % column_block > 0)
    {
        tail_.flops(&add, &mul, &fma);
        total += add + mul + fma;
    }
    return total;
}

void hpxfft::util::strided_columns::print_plans(FILE *stream)
{
    fprintf(stream, "FFTW c2c strided plan of the columns (%zu rows):\n", n_row_);
    full_.print_plan(stream);
    fprintf(stream, "\n");
    if (n_col_ > column_block && n_col_ % column_block > 0)
    {
        fprintf(stream, "FFTW c2c strided plan of the last %zu columns:\n", n_col_ % column_block);
        tail_.print_plan(stream);
        fprintf(stream, "\n");
    }
}

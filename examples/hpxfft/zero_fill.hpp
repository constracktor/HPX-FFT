#pragma once

#include <algorithm>
#include <cstddef>
#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>

// zero a freshly allocated (uninitialized) vector with all worker threads of the locality instead of the single
// threaded constructor loop; the pages are first touched by the threads that later use them
template <typename Vec>
void zero_in_parallel(Vec &v, std::size_t n_rows)
{
    const std::size_t row_size = n_rows == 0 ? 0 : v.size() / n_rows;
    auto *p = v.data();
    hpx::experimental::for_loop(hpx::execution::par,
                                std::size_t(0),
                                n_rows,
                                [&](std::size_t i) { std::fill_n(p + i * row_size, row_size, 0.0); });
}

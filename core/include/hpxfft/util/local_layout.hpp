#pragma once
#ifndef hpxfft_util_local_layout_H_INCLUDED
#define hpxfft_util_local_layout_H_INCLUDED

#include <cstddef>

namespace hpxfft::util
{
// The block of one locality in the device-resident API of a distributed GPU class (layout()): what the caller buffer
// holds before and after the transform. The input is in_rows rows of in_row_len doubles (the padded real rows of the
// r2c layout, 2 * (n / 2 + 1) doubles; real values beyond n are ignored), the first of them the global row
// in_offset. The output (in the same buffer, from its start) is out_n0 x out_n1 x out_n2 complex values (interleaved
// re, im doubles; out_n2 = 1 for 2D), its first index the global index out_offset of the distributed dimension.
// buffer_doubles: the capacity the buffer needs, the larger of the input and the output block (with uneven splits the
// transposed output can be larger than the input on the first localities).
struct local_layout
{
    std::size_t in_rows = 0;
    std::size_t in_row_len = 0;
    std::size_t in_offset = 0;
    std::size_t out_n0 = 0;
    std::size_t out_n1 = 0;
    std::size_t out_n2 = 1;
    std::size_t out_offset = 0;
    bool transposed = false;
    std::size_t buffer_doubles = 0;
};
}  // namespace hpxfft::util
#endif  // hpxfft_util_local_layout_H_INCLUDED

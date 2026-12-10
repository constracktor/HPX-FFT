#pragma once
#ifndef hpxfft_util_local_layout_H_INCLUDED
#define hpxfft_util_local_layout_H_INCLUDED

#include <cstddef>

namespace hpxfft::util
{
// The block of one locality in the device-resident API of a distributed GPU class (layout()): what the caller buffer
// holds before and after the transform.
//
// Input: in_rows rows of in_row_len doubles (the padded real rows of the r2c layout), forming an in_n0 x in_n1 block
// (in_n1 = 1 for 2D) whose first row has the global indices (in_offset, in_offset1).
// Output (in the same buffer): out_n0 x out_n1 x out_n2 complex values (interleaved, row major; out_n2 = 1 for 2D), the
// first at the global indices (out_offset, out_offset1, out_offset2) of the output dimensions of the class.
// buffer_doubles: the capacity the buffer needs, the larger of the input and the output block (or more if the transform
// keeps an intermediate block in the buffer).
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
    // the input rows as a block of the first two dimensions, and the offsets of the further dimensions
    std::size_t in_n0 = 0;
    std::size_t in_n1 = 1;
    std::size_t in_offset1 = 0;
    std::size_t out_offset1 = 0;
    std::size_t out_offset2 = 0;
};
}  // namespace hpxfft::util
#endif  // hpxfft_util_local_layout_H_INCLUDED

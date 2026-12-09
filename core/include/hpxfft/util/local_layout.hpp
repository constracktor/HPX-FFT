#pragma once
#ifndef hpxfft_util_local_layout_H_INCLUDED
#define hpxfft_util_local_layout_H_INCLUDED

#include <cstddef>

namespace hpxfft::util
{
// The block of one locality in the device-resident API of a distributed GPU class (layout()): what the caller buffer
// holds before and after the transform.
//
// Input: in_rows rows of in_row_len doubles (the padded real rows of the r2c layout, 2 * (n / 2 + 1) doubles for n
// real values in the last dimension; real values beyond n are ignored). The rows form an in_n0 x in_n1 block
// (in_rows = in_n0 * in_n1; in_n1 = 1 for 2D) whose first row has the global indices (in_offset, in_offset1) in the
// first two dimensions.
//
// Output (in the same buffer, from its start): out_n0 x out_n1 x out_n2 complex values (interleaved re, im doubles,
// row major; out_n2 = 1 for 2D), the first of them at the global indices (out_offset, out_offset1, out_offset2) of the
// output dimensions, which the class documents (e.g. (y, z, x) for a transposed 3D output).
//
// buffer_doubles: the capacity the buffer needs, the larger of the input and the output block (with uneven splits the
// output can be larger than the input on the first localities), or more if the transform keeps an intermediate block
// in the buffer (the x pencils of pencil_gpu, see there).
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

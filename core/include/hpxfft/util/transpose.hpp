#pragma once
#ifndef hpxfft_util_transpose_H_INCLUDED
#define hpxfft_util_transpose_H_INCLUDED

#include <algorithm>
#include <cstddef>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace hpxfft::util
{
// edge length (in complex values) of the square tiles of transpose_complex
constexpr std::size_t transpose_tile = 8;

// number of tiles of transpose_tile values that cover n values
inline std::size_t transpose_tiles(const std::size_t n) { return (n + transpose_tile - 1) / transpose_tile; }

// Out-of-place transpose of a matrix of complex values stored as pairs of doubles:
// dst(c, r) = src(r, c) for r < rows and c < cols, with
//   src(r, c) = (src[r * src_ld + 2 * c], src[r * src_ld + 2 * c + 1]),
//   dst(c, r) = (dst[c * dst_ld + 2 * r], dst[c * dst_ld + 2 * r + 1]).
// The leading dimensions are in doubles. The matrix is processed in tiles of transpose_tile^2 values, so the strided
// accesses of one tile stay within a few cache lines and pages (a plain loop over a large matrix touches one cache line
// and often one page per element). The tile size is not arbitrary: 16 and larger conflict in the cache sets for the
// power of two strides plus one value that padded FFT rows have, and are several times slower than 8.
inline void transpose_complex(
    const double *src, std::size_t src_ld, double *dst, std::size_t dst_ld, std::size_t rows, std::size_t cols)
{
    for (std::size_t r0 = 0; r0 < rows; r0 += transpose_tile)
    {
        const std::size_t r1 = std::min(r0 + transpose_tile, rows);
        for (std::size_t c0 = 0; c0 < cols; c0 += transpose_tile)
        {
            const std::size_t c1 = std::min(c0 + transpose_tile, cols);
            for (std::size_t r = r0; r < r1; ++r)
            {
                for (std::size_t c = c0; c < c1; ++c)
                {
#if defined(__SSE2__)
                    _mm_storeu_pd(dst + c * dst_ld + 2 * r, _mm_loadu_pd(src + r * src_ld + 2 * c));
#else
                    dst[c * dst_ld + 2 * r] = src[r * src_ld + 2 * c];
                    dst[c * dst_ld + 2 * r + 1] = src[r * src_ld + 2 * c + 1];
#endif
                }
            }
        }
    }
}
}  // namespace hpxfft::util
#endif  // hpxfft_util_transpose_H_INCLUDED

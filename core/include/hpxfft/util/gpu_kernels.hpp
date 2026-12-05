#pragma once
#ifndef hpxfft_util_gpu_kernels_H_INCLUDED
#define hpxfft_util_gpu_kernels_H_INCLUDED

#include <cstddef>
#include <cuda_runtime.h>

// Launchers of the device kernels (gpu_kernels.cu). The header does not include any HPX header: it is safe to include
// in translation units compiled by nvcc and by the host compiler alike. All launchers are asynchronous on `stream`.
// Complex values are double2 (re, im), the layout of cufftDoubleComplex and of the interleaved doubles of vector_2d.
namespace hpxfft::util::gpu
{
// Transposes a matrix of `rows` x `cols` complex values: out[c * ld_out + r] = in[r * ld_in + c]. ld_in and ld_out are
// row lengths in complex values. Used to unpack a received block directly into its position of the transposed output
// (pass out already offset to the block start): 32x32 tiles through shared memory, coalesced on both sides.
void transpose_complex(const double2 *in,
                       std::size_t ld_in,
                       double2 *out,
                       std::size_t ld_out,
                       std::size_t rows,
                       std::size_t cols,
                       cudaStream_t stream);

// Copies a block of `rows` x `cols` complex values (row lengths ld_src and ld_dst in complex values, any of them may
// differ from cols): the pack step that splits a matrix into the blocks for the other localities.
void copy_block(const double2 *src,
                std::size_t ld_src,
                double2 *dst,
                std::size_t ld_dst,
                std::size_t rows,
                std::size_t cols,
                cudaStream_t stream);
}  // namespace hpxfft::util::gpu
#endif  // hpxfft_util_gpu_kernels_H_INCLUDED

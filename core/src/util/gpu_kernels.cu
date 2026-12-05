#include "../../include/hpxfft/util/gpu_kernels.hpp"

#include "../../include/hpxfft/util/cuda_check.hpp"
#include <algorithm>

namespace
{
constexpr int tile = 32;
constexpr int block_rows = 8;

__global__ void transpose_kernel(const double2 *__restrict__ in,
                                 const std::size_t ld_in,
                                 double2 *__restrict__ out,
                                 const std::size_t ld_out,
                                 const std::size_t rows,
                                 const std::size_t cols)
{
    // +1 column: no bank conflicts on the transposed read
    __shared__ double2 buf[tile][tile + 1];
    const std::size_t c0 = std::size_t(blockIdx.x) * tile;
    // the tiles of rows are strided over the blocks in y (gridDim.y is at most 65535): one pass unless there are more
    // row tiles than that
    for (std::size_t r0 = std::size_t(blockIdx.y) * tile; r0 < rows; r0 += std::size_t(gridDim.y) * tile)
    {
        if (r0 != std::size_t(blockIdx.y) * tile)
        {
            // the previous tile was read out of the buffer by all threads (the condition is uniform in the block)
            __syncthreads();
        }
        for (int j = 0; j < tile; j += block_rows)
        {
            const std::size_t r = r0 + threadIdx.y + j;
            const std::size_t c = c0 + threadIdx.x;
            if (r < rows && c < cols)
            {
                buf[threadIdx.y + j][threadIdx.x] = in[r * ld_in + c];
            }
        }
        __syncthreads();
        for (int j = 0; j < tile; j += block_rows)
        {
            const std::size_t c = c0 + threadIdx.y + j;
            const std::size_t r = r0 + threadIdx.x;
            if (r < rows && c < cols)
            {
                out[c * ld_out + r] = buf[threadIdx.x][threadIdx.y + j];
            }
        }
    }
}

__global__ void copy_box3d_kernel(
    const double2 *__restrict__ in,
    const std::size_t is0,
    const std::size_t is1,
    const std::size_t is2,
    double2 *__restrict__ out,
    const std::size_t os0,
    const std::size_t os1,
    const std::size_t os2,
    const std::size_t n0,
    const std::size_t n1,
    const std::size_t n2)
{
    const std::size_t total = n0 * n1 * n2;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += std::size_t(gridDim.x) * blockDim.x)
    {
        const std::size_t i2 = i % n2;
        const std::size_t rest = i / n2;
        const std::size_t i1 = rest % n1;
        const std::size_t i0 = rest / n1;
        out[i0 * os0 + i1 * os1 + i2 * os2] = in[i0 * is0 + i1 * is1 + i2 * is2];
    }
}
}  // namespace

namespace hpxfft::util::gpu
{
void transpose_complex(const double2 *in,
                       const std::size_t ld_in,
                       double2 *out,
                       const std::size_t ld_out,
                       const std::size_t rows,
                       const std::size_t cols,
                       cudaStream_t stream)
{
    if (rows == 0 || cols == 0)
    {
        return;
    }
    const dim3 block(tile, block_rows);
    // gridDim.y is limited to 65535 blocks (2^31 - 1 in x): above that the kernel loops over the row tiles
    constexpr std::size_t max_grid_y = 65'535;
    const dim3 grid(static_cast<unsigned>((cols + tile - 1) / tile),
                    static_cast<unsigned>(std::min<std::size_t>((rows + tile - 1) / tile, max_grid_y)));
    transpose_kernel<<<grid, block, 0, stream>>>(in, ld_in, out, ld_out, rows, cols);
    HPXFFT_CUDA_CHECK(cudaGetLastError());
}

void copy_block(const double2 *src,
                const std::size_t ld_src,
                double2 *dst,
                const std::size_t ld_dst,
                const std::size_t rows,
                const std::size_t cols,
                cudaStream_t stream)
{
    if (rows == 0 || cols == 0)
    {
        return;
    }
    HPXFFT_CUDA_CHECK(cudaMemcpy2DAsync(
        dst,
        ld_dst * sizeof(double2),
        src,
        ld_src * sizeof(double2),
        cols * sizeof(double2),
        rows,
        cudaMemcpyDeviceToDevice,
        stream));
}

void copy_box3d(const double2 *in,
                const std::size_t is0,
                const std::size_t is1,
                const std::size_t is2,
                double2 *out,
                const std::size_t os0,
                const std::size_t os1,
                const std::size_t os2,
                const std::size_t n0,
                const std::size_t n1,
                const std::size_t n2,
                cudaStream_t stream)
{
    const std::size_t total = n0 * n1 * n2;
    if (total == 0)
    {
        return;
    }
    const unsigned block = 256;
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>((total + block - 1) / block, 65'535u * 8u));
    copy_box3d_kernel<<<grid, block, 0, stream>>>(in, is0, is1, is2, out, os0, os1, os2, n0, n1, n2);
    HPXFFT_CUDA_CHECK(cudaGetLastError());
}
}  // namespace hpxfft::util::gpu

#include "../../include/hpxfft/util/gpu_kernels.hpp"

#include "../../include/hpxfft/util/cuda_check.hpp"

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
    const std::size_t r0 = std::size_t(blockIdx.y) * tile;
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
    const dim3 grid(static_cast<unsigned>((cols + tile - 1) / tile), static_cast<unsigned>((rows + tile - 1) / tile));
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
}  // namespace hpxfft::util::gpu

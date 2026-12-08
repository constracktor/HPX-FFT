#include "../../core/include/hpxfft/util/cuda_check.hpp"
#include "../../core/include/hpxfft/util/device_buffer.hpp"
#include "../../core/include/hpxfft/util/gpu_kernels.hpp"
#include "common_gpu.hpp"
#include <vector>

namespace
{
struct host_matrix
{
    std::size_t rows, cols;
    std::vector<double2> v;

    host_matrix(std::size_t r, std::size_t c) :
        rows(r),
        cols(c),
        v(r * c)
    {
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            v[i] = make_double2(double(i), -double(i) * 0.5);
        }
    }
};
}  // namespace

TEST_CASE("gpu transpose_complex matches the host transpose", "[gpu][kernels]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    cudaStream_t stream;
    HPXFFT_CUDA_CHECK(cudaStreamCreate(&stream));
    // non square, not multiples of the 32x32 tile, a single row and a single column
    const std::size_t shapes[][2] = {
        { 1, 1 }, { 1, 70 }, { 70, 1 }, { 31, 33 }, { 32, 32 }, { 33, 31 }, { 100, 257 }
    };
    for (const auto &shape : shapes)
    {
        const std::size_t rows = shape[0], cols = shape[1];
        // padded leading dimensions and a destination offset, as for an unpacked block inside the transposed output
        const std::size_t ld_in = cols + 3, ld_out = rows + 5, offset = 2;
        host_matrix in(rows, ld_in);
        host_matrix out(cols, ld_out);
        for (auto &e : out.v)
        {
            e = make_double2(-1.0, -1.0);
        }
        hpxfft::util::device_buffer<double2> d_in(in.v.size(), stream), d_out(out.v.size(), stream);
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(d_in.data(), in.v.data(), d_in.bytes(), cudaMemcpyHostToDevice, stream));
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(d_out.data(), out.v.data(), d_out.bytes(), cudaMemcpyHostToDevice, stream));
        hpxfft::util::gpu::transpose_complex(d_in.data(), ld_in, d_out.data() + offset, ld_out, rows, cols, stream);
        std::vector<double2> result(out.v.size());
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(result.data(), d_out.data(), d_out.bytes(), cudaMemcpyDeviceToHost, stream));
        HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::size_t wrong = 0;
        for (std::size_t c = 0; c < cols; ++c)
        {
            for (std::size_t r = 0; r < rows; ++r)
            {
                const double2 e = in.v[r * ld_in + c], g = result[c * ld_out + offset + r];
                wrong += (e.x != g.x || e.y != g.y);
            }
        }
        // values outside of the block are untouched
        for (std::size_t c = 0; c < cols; ++c)
        {
            for (std::size_t j = 0; j < ld_out; ++j)
            {
                if (j < offset || j >= offset + rows)
                {
                    wrong += (result[c * ld_out + j].x != -1.0);
                }
            }
        }
        INFO("rows " << rows << " cols " << cols);
        CHECK(wrong == 0);
    }
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST_CASE("gpu transpose_complex handles more row tiles than the grid has blocks in y", "[gpu][kernels]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    cudaStream_t stream;
    HPXFFT_CUDA_CHECK(cudaStreamCreate(&stream));
    // 71875 tiles of 32 rows: more than the 65535 blocks a grid can have in y
    const std::size_t rows = 2'300'000, cols = 3;
    std::size_t wrong = 0;
    {  // the device buffers must be freed before the stream is destroyed
        host_matrix in(rows, cols);
        std::vector<double2> result(cols * rows, make_double2(-1.0, -1.0));
        hpxfft::util::device_buffer<double2> d_in(in.v.size(), stream), d_out(result.size(), stream);
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(d_in.data(), in.v.data(), d_in.bytes(), cudaMemcpyHostToDevice, stream));
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(d_out.data(), result.data(), d_out.bytes(), cudaMemcpyHostToDevice, stream));
        hpxfft::util::gpu::transpose_complex(d_in.data(), cols, d_out.data(), rows, rows, cols, stream);
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(result.data(), d_out.data(), d_out.bytes(), cudaMemcpyDeviceToHost, stream));
        HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t c = 0; c < cols; ++c)
        {
            for (std::size_t r = 0; r < rows; ++r)
            {
                const double2 e = in.v[r * cols + c], g = result[c * rows + r];
                wrong += (e.x != g.x || e.y != g.y);
            }
        }
    }
    CHECK(wrong == 0);
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST_CASE("gpu copy_block copies a sub-matrix between different leading dimensions", "[gpu][kernels]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    cudaStream_t stream;
    HPXFFT_CUDA_CHECK(cudaStreamCreate(&stream));
    const std::size_t rows = 17, ld_src = 40, cols = 9, col_begin = 13;
    std::size_t wrong = 0;
    {  // the device buffers must be freed before the stream is destroyed
        host_matrix src(rows, ld_src);
        std::vector<double2> result(rows * cols);
        hpxfft::util::device_buffer<double2> d_src(src.v.size(), stream), d_dst(result.size(), stream);
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(d_src.data(), src.v.data(), d_src.bytes(), cudaMemcpyHostToDevice, stream));
        hpxfft::util::gpu::copy_block(d_src.data() + col_begin, ld_src, d_dst.data(), cols, rows, cols, stream);
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(result.data(), d_dst.data(), d_dst.bytes(), cudaMemcpyDeviceToHost, stream));
        HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t r = 0; r < rows; ++r)
        {
            for (std::size_t c = 0; c < cols; ++c)
            {
                const double2 e = src.v[r * ld_src + col_begin + c], g = result[r * cols + c];
                wrong += (e.x != g.x || e.y != g.y);
            }
        }
    }
    CHECK(wrong == 0);
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST_CASE("gpu copy_box3d permutes a box with uneven extents", "[gpu][kernels]")
{
    HPXFFT_REQUIRE_CUDA_DEVICE();
    cudaStream_t stream;
    HPXFFT_CUDA_CHECK(cudaStreamCreate(&stream));
    // a box of n0 x n1 x n2 inside a larger input (offset, padded strides), written to an output in another order of
    // the dimensions: out[i2][i0][i1] (i1 contiguous), with a padded output too. Extents not multiples of the tiles.
    const std::size_t N0 = 7, N1 = 11, N2 = 37;      // input array, i2 contiguous
    const std::size_t n0 = 5, n1 = 9, n2 = 33;       // the box
    const std::size_t o0 = 1, o1 = 2, o2 = 3;        // its start in the input
    const std::size_t is2 = 1, is1 = N2, is0 = N1 * N2;
    const std::size_t ld1 = n1 + 3;                  // padded output rows
    const std::size_t os1 = 1, os0 = ld1, os2 = n0 * ld1;
    const std::size_t in_size = N0 * N1 * N2, out_size = n2 * os2;
    std::size_t wrong = 0, untouched = 0;
    {  // the device buffers must be freed before the stream is destroyed
        host_matrix in(1, in_size);
        const double2 fill = make_double2(-7.0, 7.0);
        std::vector<double2> result(out_size, fill);
        hpxfft::util::device_buffer<double2> d_in(in_size, stream), d_out(out_size, stream);
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(d_in.data(), in.v.data(), d_in.bytes(), cudaMemcpyHostToDevice, stream));
        HPXFFT_CUDA_CHECK(cudaMemcpyAsync(d_out.data(), result.data(), d_out.bytes(), cudaMemcpyHostToDevice, stream));
        hpxfft::util::gpu::copy_box3d(d_in.data() + o0 * is0 + o1 * is1 + o2 * is2,
                                      is0,
                                      is1,
                                      is2,
                                      d_out.data(),
                                      os0,
                                      os1,
                                      os2,
                                      n0,
                                      n1,
                                      n2,
                                      stream);
        HPXFFT_CUDA_CHECK(
            cudaMemcpyAsync(result.data(), d_out.data(), d_out.bytes(), cudaMemcpyDeviceToHost, stream));
        HPXFFT_CUDA_CHECK(cudaStreamSynchronize(stream));
        // host reference
        std::vector<double2> expected(out_size, fill);
        for (std::size_t i0 = 0; i0 < n0; ++i0)
        {
            for (std::size_t i1 = 0; i1 < n1; ++i1)
            {
                for (std::size_t i2 = 0; i2 < n2; ++i2)
                {
                    expected[i0 * os0 + i1 * os1 + i2 * os2] =
                        in.v[(o0 + i0) * is0 + (o1 + i1) * is1 + (o2 + i2) * is2];
                }
            }
        }
        for (std::size_t i = 0; i < out_size; ++i)
        {
            wrong += (expected[i].x != result[i].x || expected[i].y != result[i].y);
            untouched += (result[i].x == fill.x && result[i].y == fill.y);
        }
    }
    CHECK(wrong == 0);
    // the padding of the output rows stays as it was
    CHECK(untouched == n2 * n0 * (ld1 - n1));
    HPXFFT_CUDA_CHECK(cudaStreamDestroy(stream));
}

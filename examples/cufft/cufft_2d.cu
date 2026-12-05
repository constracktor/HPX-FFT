// Single GPU 2D r2c FFT with plain cuFFT (cufftPlan2d): the reference (upper bound) for hpxfft_shared_loop_gpu_2d.
// Usage: cufft_2d <nx> <ny> [iterations]. Prints the GPU time of the transform without and with the host copies.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cufft.h>
#include <vector>

#define CHECK(call)                                                                                                    \
    do {                                                                                                               \
        cudaError_t e_ = (call);                                                                                       \
        if (e_ != cudaSuccess)                                                                                         \
        {                                                                                                              \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                           \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

int main(int argc, char **argv)
{
    const int nx = argc > 1 ? std::atoi(argv[1]) : 1024;
    const int ny = argc > 2 ? std::atoi(argv[2]) : 1024;
    const int iters = argc > 3 ? std::atoi(argv[3]) : 10;
    const int dcy = ny / 2 + 1;
    // in place: nx rows of 2 * dcy doubles (padded real input, then interleaved complex output)
    const std::size_t count = std::size_t(nx) * 2 * dcy;
    std::vector<double> host(count, 0.0);
    for (int i = 0; i < nx; ++i)
    {
        for (int j = 0; j < ny; ++j)
        {
            host[std::size_t(i) * 2 * dcy + j] = double(j);
        }
    }
    double *d = nullptr;
    CHECK(cudaMalloc(&d, count * sizeof(double)));
    cufftHandle plan;
    // a row-major nx x ny real matrix: nx is the slow dimension
    if (cufftPlan2d(&plan, nx, ny, CUFFT_D2Z) != CUFFT_SUCCESS)
    {
        std::fprintf(stderr, "cufftPlan2d failed\n");
        return 1;
    }
    cudaEvent_t e0, e1, e2, e3;
    CHECK(cudaEventCreate(&e0));
    CHECK(cudaEventCreate(&e1));
    CHECK(cudaEventCreate(&e2));
    CHECK(cudaEventCreate(&e3));
    std::printf("nx;ny;iteration;h2d;fft;d2h;total\n");
    for (int it = 0; it < iters + 1; ++it)
    {
        CHECK(cudaEventRecord(e0));
        CHECK(cudaMemcpy(d, host.data(), count * sizeof(double), cudaMemcpyHostToDevice));
        CHECK(cudaEventRecord(e1));
        if (cufftExecD2Z(plan, d, reinterpret_cast<cufftDoubleComplex *>(d)) != CUFFT_SUCCESS)
        {
            std::fprintf(stderr, "cufftExecD2Z failed\n");
            return 1;
        }
        CHECK(cudaEventRecord(e2));
        CHECK(cudaMemcpy(host.data(), d, count * sizeof(double), cudaMemcpyDeviceToHost));
        CHECK(cudaEventRecord(e3));
        CHECK(cudaEventSynchronize(e3));
        float h2d, fft, d2h, total;
        CHECK(cudaEventElapsedTime(&h2d, e0, e1));
        CHECK(cudaEventElapsedTime(&fft, e1, e2));
        CHECK(cudaEventElapsedTime(&d2h, e2, e3));
        CHECK(cudaEventElapsedTime(&total, e0, e3));
        if (it > 0)  // the first iteration warms up
        {
            std::printf("%d;%d;%d;%g;%g;%g;%g\n", nx, ny, it, h2d * 1e-3, fft * 1e-3, d2h * 1e-3, total * 1e-3);
        }
        // restore the input of the next iteration
        for (int i = 0; i < nx; ++i)
        {
            for (int j = 0; j < ny; ++j)
            {
                host[std::size_t(i) * 2 * dcy + j] = double(j);
            }
            for (int j = ny; j < 2 * dcy; ++j)
            {
                host[std::size_t(i) * 2 * dcy + j] = 0.0;
            }
        }
    }
    cufftDestroy(plan);
    CHECK(cudaFree(d));
    return 0;
}

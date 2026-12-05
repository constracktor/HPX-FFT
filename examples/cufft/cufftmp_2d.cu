// Distributed 2D r2c FFT with NVIDIA's cuFFTMp (one GPU per MPI rank, slab decomposition): the GPU counterpart of the FFTW MPI
// references, to compare with hpxfft_distributed_loop_gpu_2d. Timing reference only: it runs the library's default
// distribution (real input distributed along x, complex output along y; both locally contiguous, no host copies) on a
// zero-filled array, the cost of a transform does not depend on the values.
// Usage: mpiexec -n P cufftmp_2d <nx> <ny> [iterations]; needs NVSHMEM (NVSHMEM_BOOTSTRAP=MPI, its library directory in
// LD_LIBRARY_PATH). Prints, on rank 0, a CSV line per iteration: nx;ny;ranks;iteration;fft (s, GPU events, one rank).
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cufftMp.h>
#include <cufftXt.h>
#include <mpi.h>
#include <string>

#define CUDA_CHECK(call)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t e_ = (call);                                                                                       \
        if (e_ != cudaSuccess)                                                                                         \
        {                                                                                                              \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                           \
            MPI_Abort(MPI_COMM_WORLD, 1);                                                                              \
        }                                                                                                              \
    } while (0)

#define CUFFT_CHECK(call)                                                                                              \
    do                                                                                                                 \
    {                                                                                                                  \
        cufftResult r_ = (call);                                                                                       \
        if (r_ != CUFFT_SUCCESS)                                                                                       \
        {                                                                                                              \
            std::fprintf(stderr, "%s:%d: cufft error %d\n", __FILE__, __LINE__, int(r_));                              \
            MPI_Abort(MPI_COMM_WORLD, 1);                                                                              \
        }                                                                                                              \
    } while (0)

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const int nx = argc > 1 ? std::atoi(argv[1]) : 1024;
    const int ny = argc > 2 ? std::atoi(argv[2]) : 1024;
    const int iters = argc > 3 ? std::atoi(argv[3]) : 10;
    // optional 4th argument "c2c": a complex-to-complex plan (to tell a problem of the setup from one of the r2c plan)
    const bool c2c = argc > 4 && std::string(argv[4]) == "c2c";
    // one GPU per rank: the local rank selects the device
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    const char *local = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    CUDA_CHECK(cudaSetDevice((local ? std::atoi(local) : rank) % ndev));

    cufftHandle plan;
    CUFFT_CHECK(cufftCreate(&plan));
    MPI_Comm comm = MPI_COMM_WORLD;
    size_t workspace = 0;
    CUFFT_CHECK(cufftMpMakePlan2d(plan, nx, ny, c2c ? CUFFT_Z2Z : CUFFT_D2Z, &comm, CUFFT_COMM_MPI, &workspace));
    cudaLibXtDesc *desc = nullptr;
    CUFFT_CHECK(cufftXtMalloc(plan, &desc, CUFFT_XT_FORMAT_DISTRIBUTED_INPUT));
    // zero the local data of the descriptor
    for (int i = 0; i < desc->descriptor->nGPUs; ++i)
    {
        CUDA_CHECK(cudaMemset(desc->descriptor->data[i], 0, desc->descriptor->size[i]));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    if (rank == 0)
    {
        std::printf("nx;ny;ranks;iteration;fft\n");
    }
    for (int it = 0; it < iters + 1; ++it)
    {
        MPI_Barrier(MPI_COMM_WORLD);
        CUDA_CHECK(cudaEventRecord(e0));
        CUFFT_CHECK(cufftXtExecDescriptor(plan, desc, desc, CUFFT_FORWARD));
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        // the transform ends when the slowest rank is done
        float slowest = 0.0f;
        MPI_Reduce(&ms, &slowest, 1, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0 && it > 0)  // the first iteration warms up
        {
            std::printf("%d;%d;%d;%d;%g\n", nx, ny, size, it, slowest * 1e-3);
        }
    }
    CUFFT_CHECK(cufftXtFree(desc));
    CUFFT_CHECK(cufftDestroy(plan));
    MPI_Finalize();
    return 0;
}

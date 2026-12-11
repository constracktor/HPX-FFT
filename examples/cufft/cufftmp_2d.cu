// Distributed 2D (or 3D) FFT with NVIDIA's cuFFTMp (one GPU per MPI rank, slab decomposition, data stays on the GPUs):
// the GPU counterpart of the FFTW MPI references, to compare with the hpxfft GPU classes. Double precision
// complex-to-complex (c2c, the default) or real-to-complex (r2c; r2c32: single precision). cuFFTMp reports every misuse
// as CUFFT_INTERNAL_ERROR; what it needs here: a user stream (cufftSetStream), the in-place descriptor format, for the
// 2D r2c the subformats INPLACE / INPLACE_SHUFFLED set before the plan is made, and the descriptor's subFormat restored
// before each repeated 2D r2c. A unit impulse is transformed once and the result checked; the timing then repeats the
// transform. Usage: mpiexec -n P cufftmp_2d <nx> <ny> [iterations] [c2c|r2c|r2c32] [inplace|distributed] [nz: a 3D
// transform nx x ny x nz]; needs NVSHMEM (NVSHMEM_BOOTSTRAP=MPI, its library directory in LD_LIBRARY_PATH); all ranks
// must see all GPUs of the node. Prints, on rank 0, a CSV line per iteration: nx;ny;ranks;iteration;fft (s, GPU events,
// slowest rank).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cufftMp.h>
#include <cufftXt.h>
#include <mpi.h>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                                               \
    do {                                                                                                               \
        cudaError_t e_ = (call);                                                                                       \
        if (e_ != cudaSuccess)                                                                                         \
        {                                                                                                              \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                           \
            MPI_Abort(MPI_COMM_WORLD, 1);                                                                              \
        }                                                                                                              \
    } while (0)

#define CUFFT_CHECK(call)                                                                                              \
    do {                                                                                                               \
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
    const std::string kind = argc > 4 ? argv[4] : "c2c";  // c2c (double), r2c (double), r2c32 (single precision)
    const int nz = argc > 6 ? std::atoi(argv[6]) : 0;     // > 0: a 3D transform
    const bool c2c = kind == "c2c";
    const cufftType type = c2c ? CUFFT_Z2Z : (kind == "r2c32" ? CUFFT_R2C : CUFFT_D2Z);
    // optional 5th argument "distributed": the distributed-input descriptor format instead of the in-place one
    // (default)
    const bool inplace = argc <= 5 || std::string(argv[5]) == "inplace";
    // one GPU per rank: the local rank selects the device
    int ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    const char *local = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    CUDA_CHECK(cudaSetDevice((local ? std::atoi(local) : rank) % ndev));

    cufftHandle plan;
    CUFFT_CHECK(cufftCreate(&plan));
    // cuFFTMp runs on a stream of the user (as in the NVIDIA samples), not on the default stream
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUFFT_CHECK(cufftSetStream(plan, stream));
    MPI_Comm comm = MPI_COMM_WORLD;
    size_t workspace = 0;
    // order as in the NVIDIA samples: attach the communicator, set the subformats (r2c only), then make the plan
    CUFFT_CHECK(cufftMpAttachComm(plan, CUFFT_COMM_MPI, &comm));
    if (!c2c)
    {
        // r2c: the 3D plans use the flexible distributed formats (input along x, output along y); the 2D plan only
        // supports the built-in in-place input (x slabs) and the shuffled output (y slabs)
        if (nz > 0)
        {
            CUFFT_CHECK(cufftXtSetSubformatDefault(
                plan, CUFFT_XT_FORMAT_DISTRIBUTED_INPUT, CUFFT_XT_FORMAT_DISTRIBUTED_OUTPUT));
        }
        else
        {
            CUFFT_CHECK(cufftXtSetSubformatDefault(plan, CUFFT_XT_FORMAT_INPLACE, CUFFT_XT_FORMAT_INPLACE_SHUFFLED));
        }
    }
    if (nz > 0)
    {
        CUFFT_CHECK(cufftMakePlan3d(plan, nx, ny, nz, type, &workspace));
    }
    else
    {
        CUFFT_CHECK(cufftMakePlan2d(plan, nx, ny, type, &workspace));
    }
    cudaLibXtDesc *desc = nullptr;
    CUFFT_CHECK(cufftXtMalloc(plan, &desc, inplace ? CUFFT_XT_FORMAT_INPLACE : CUFFT_XT_FORMAT_DISTRIBUTED_INPUT));
    // zero the local data of the descriptor
    for (int i = 0; i < desc->descriptor->nGPUs; ++i)
    {
        CUDA_CHECK(cudaMemset(desc->descriptor->data[i], 0, desc->descriptor->size[i]));
    }
    // c2c: a unit impulse at the first point of rank 0 must give 1 + 0i at every output point (whatever the layout)
    if (rank == 0)
    {
        const double one[2] = { 1.0, 0.0 };
        const float one32[2] = { 1.0f, 0.0f };
        const bool single = type == CUFFT_R2C;
        CUDA_CHECK(cudaMemcpy(desc->descriptor->data[0],
                              single ? (const void *) one32 : (const void *) one,
                              single ? sizeof(one32) : sizeof(one),
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    if (rank == 0)
    {
        std::printf("nx;ny;ranks;iteration;fft\n");
    }
    for (int it = 0; it < iters + 1; ++it)
    {
        if (it > 0 && !c2c && nz == 0)
        {
            // the 2D r2c transforms in place from the x slab layout into the shuffled y slab layout: restore the input
            // (zeros, outside of the timed region) before the next transform
            for (int i = 0; i < desc->descriptor->nGPUs; ++i)
            {
                CUDA_CHECK(cudaMemset(desc->descriptor->data[i], 0, desc->descriptor->size[i]));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            // the descriptor records the layout of its data: after the transform it holds the shuffled output
            desc->subFormat = CUFFT_XT_FORMAT_INPLACE;
        }
        MPI_Barrier(MPI_COMM_WORLD);
        CUDA_CHECK(cudaEventRecord(e0, stream));
        CUFFT_CHECK(cufftXtExecDescriptor(plan, desc, desc, CUFFT_FORWARD));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        if (it == 0 && type != CUFFT_R2C)
        {
            // the output holds 1 + 0i at every point of the (padded) local block; r2c may leave padding unset: report
            // the fraction
            const std::size_t count = desc->descriptor->size[0] / sizeof(double2);
            std::vector<double2> out(count);
            CUDA_CHECK(
                cudaMemcpy(out.data(), desc->descriptor->data[0], count * sizeof(double2), cudaMemcpyDeviceToHost));
            std::size_t good = 0;
            for (const double2 &v : out)
            {
                good += (std::abs(v.x - 1.0) < 1e-9 && std::abs(v.y) < 1e-9);
            }
            double frac = double(good) / double(count), min_frac = 0.0;
            MPI_Reduce(&frac, &min_frac, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
            if (rank == 0)
            {
                std::fprintf(
                    stderr,
                    "impulse check: fraction of output points equal to 1 + 0i: %g%s\n",
                    min_frac,
                    c2c ? (min_frac > 0.999999 ? " (ok)" : " (WRONG)") : " (r2c: the descriptor may include padding)");
            }
        }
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

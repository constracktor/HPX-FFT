cmake_minimum_required(VERSION 3.23)
# Default architecture (A100) unless given by the user
# (-DCMAKE_CUDA_ARCHITECTURES or the CUDAARCHS environment variable). Set before
# project() enables CUDA, which would fix the default of the compiler (e.g.
# sm_52) otherwise.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES
      80
      CACHE STRING "CUDA architectures of the kernels")
endif()
project(cufft_examples LANGUAGES CXX CUDA)

# plain cuFFT reference of the GPU examples (no HPX)
find_package(CUDAToolkit 12.4 REQUIRED)
add_executable(cufft_2d cufft_2d.cu)
target_link_libraries(cufft_2d PRIVATE CUDA::cufft CUDA::cudart)

# cuFFTMp reference (distributed, MPI + NVSHMEM): only with -DCUFFTMP_ROOT=<dir
# with include/cufftMp.h and lib/libcufftMp.so*> and an MPI (-DMPI_ROOT / the
# usual FindMPI variables)
if(CUFFTMP_ROOT)
  find_package(MPI REQUIRED COMPONENTS CXX)
  find_library(
    CUFFTMP_LIBRARY
    NAMES cufftMp libcufftMp.so.11
    PATHS ${CUFFTMP_ROOT}/lib REQUIRED)
  add_executable(cufftmp_2d cufftmp_2d.cu)
  target_include_directories(cufftmp_2d PRIVATE ${CUFFTMP_ROOT}/include)
  target_link_libraries(cufftmp_2d PRIVATE ${CUFFTMP_LIBRARY} MPI::MPI_CXX
                                           CUDA::cudart)
endif()

cmake_minimum_required(VERSION 3.23)
project(p3dfft_example CXX)

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)

find_package(PkgConfig REQUIRED)
pkg_search_module(FFTW REQUIRED fftw3 IMPORTED_TARGET)

find_library(
  FFTW_OMP_LIB
  NAMES "fftw3_omp"
  PATHS $ENV{FFTW_DIR})

# P3DFFT
find_library(P3DFFT_LIB NAMES p3dfft.3 p3dfft)
find_path(P3DFFT_INCLUDE_DIR p3dfft.h)
# P3DFFT calls single-precision FFTW (fftwf_*), so link libfftw3f and
# libfftw3f_omp.
find_library(
  FFTW_SINGLE_OMP_LIB
  NAMES "fftw3f_omp"
  PATHS $ENV{FFTW_DIR})
find_library(
  FFTW_SINGLE_LIB
  NAMES "fftw3f"
  PATHS $ENV{FFTW_DIR})
if(P3DFFT_LIB AND P3DFFT_INCLUDE_DIR)
  add_executable(p3dfft_mpi_omp p3dfft_mpi_omp.cpp)
  target_include_directories(p3dfft_mpi_omp PRIVATE ${P3DFFT_INCLUDE_DIR}
                                                    ${CMAKE_CURRENT_LIST_DIR}/../common)
  target_link_libraries(
    p3dfft_mpi_omp
    ${P3DFFT_LIB}
    PkgConfig::FFTW
    ${FFTW_OMP_LIB}
    ${FFTW_SINGLE_LIB}
    ${FFTW_SINGLE_OMP_LIB}
    OpenMP::OpenMP_CXX
    MPI::MPI_CXX
    gfortran
    m)
else()
  message(FATAL_ERROR "P3DFFT++ not found: install p3dfft3 (spack install p3dfft3@develop +fftw +mpi) and load it")
endif()


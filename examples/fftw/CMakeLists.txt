cmake_minimum_required(VERSION 3.23)
project(fftw_examples CXX)

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)

find_package(PkgConfig REQUIRED)
pkg_search_module(FFTW REQUIRED fftw3 IMPORTED_TARGET)

# MPI+POSIX Threads
find_library(
  FFTW_TH_MPI_LIB
  NAMES "fftw3_mpi"
  PATHS $ENV{FFTW_TH_DIR})
find_library(
  FFTW_TH_LIB
  NAMES "fftw3_threads"
  PATHS $ENV{FFTW_TH_DIR})
add_executable(fftw_mpi_threads_2d fftw_mpi_threads_2d.cpp)
target_link_libraries(fftw_mpi_threads_2d PkgConfig::FFTW ${FFTW_TH_MPI_LIB}
                      ${FFTW_TH_LIB} MPI::MPI_CXX)

add_executable(fftw_mpi_threads_3d fftw_mpi_threads_3d.cpp)
target_link_libraries(fftw_mpi_threads_3d PkgConfig::FFTW ${FFTW_TH_MPI_LIB}
                      ${FFTW_TH_LIB} MPI::MPI_CXX)

# Threads
add_executable(fftw_threads_2d fftw_threads_2d.cpp)
target_link_libraries(fftw_threads_2d PkgConfig::FFTW ${FFTW_TH_LIB})

add_executable(fftw_threads_3d fftw_threads_3d.cpp)
target_link_libraries(fftw_threads_3d PkgConfig::FFTW ${FFTW_TH_LIB})

# MPI+OpenMP
find_library(
  FFTW_OMP_MPI_LIB
  NAMES "fftw3_mpi"
  PATHS $ENV{FFTW_DIR})
find_library(
  FFTW_OMP_LIB
  NAMES "fftw3_omp"
  PATHS $ENV{FFTW_DIR})
add_executable(fftw_mpi_omp_2d fftw_mpi_omp_2d.cpp)
target_link_libraries(fftw_mpi_omp_2d PkgConfig::FFTW ${FFTW_OMP_MPI_LIB}
                      ${FFTW_OMP_LIB} OpenMP::OpenMP_CXX MPI::MPI_CXX)

add_executable(fftw_mpi_omp_3d fftw_mpi_omp_3d.cpp)
target_link_libraries(fftw_mpi_omp_3d PkgConfig::FFTW ${FFTW_OMP_MPI_LIB}
                      ${FFTW_OMP_LIB} OpenMP::OpenMP_CXX MPI::MPI_CXX)

# OpenMP
add_executable(fftw_omp_2d fftw_omp_2d.cpp)
target_link_libraries(fftw_omp_2d PkgConfig::FFTW ${FFTW_OMP_LIB}
                      OpenMP::OpenMP_CXX)

add_executable(fftw_omp_3d fftw_omp_3d.cpp)
target_link_libraries(fftw_omp_3d PkgConfig::FFTW ${FFTW_OMP_LIB}
                      OpenMP::OpenMP_CXX)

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
  target_include_directories(p3dfft_mpi_omp PRIVATE ${P3DFFT_INCLUDE_DIR})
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
  message(STATUS "P3DFFT not found: p3dfft_mpi_omp is not built")
endif()

# heFFT (optional): set Heffte_ROOT (or CMAKE_PREFIX_PATH) to the heFFT install
find_package(Heffte CONFIG QUIET)
if(Heffte_FOUND AND Heffte_FFTW_FOUND)
  add_executable(heffte_mpi_2d heffte_mpi_2d.cpp)
  target_link_libraries(heffte_mpi_2d Heffte::Heffte PkgConfig::FFTW
                        ${FFTW_OMP_LIB} OpenMP::OpenMP_CXX MPI::MPI_CXX)

  add_executable(heffte_mpi_3d heffte_mpi_3d.cpp)
  target_link_libraries(heffte_mpi_3d Heffte::Heffte PkgConfig::FFTW
                        ${FFTW_OMP_LIB} OpenMP::OpenMP_CXX MPI::MPI_CXX)
else()
  message(STATUS "heFFT with FFTW backend not found: heffte_mpi_2d/3d are not built")
endif()

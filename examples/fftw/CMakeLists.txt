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

# first_touch.hpp is shared by the FFTW, P3DFFT++ and heFFT examples
foreach(
  target
  fftw_mpi_threads_2d fftw_mpi_threads_3d fftw_threads_2d fftw_threads_3d
  fftw_mpi_omp_2d fftw_mpi_omp_3d fftw_omp_2d fftw_omp_3d)
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../common)
endforeach()

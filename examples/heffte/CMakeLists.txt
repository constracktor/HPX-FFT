cmake_minimum_required(VERSION 3.23)
project(heffte_examples CXX)

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)

find_package(PkgConfig REQUIRED)
pkg_search_module(FFTW REQUIRED fftw3 IMPORTED_TARGET)

find_library(
  FFTW_OMP_LIB
  NAMES "fftw3_omp"
  PATHS $ENV{FFTW_DIR})

# heFFT: set Heffte_ROOT (or CMAKE_PREFIX_PATH) to the heFFT install (built with the FFTW backend)
find_package(Heffte CONFIG REQUIRED)
if(Heffte_FOUND AND Heffte_FFTW_FOUND)
  add_executable(heffte_mpi_2d heffte_mpi_2d.cpp)
  target_link_libraries(heffte_mpi_2d Heffte::Heffte PkgConfig::FFTW
                        ${FFTW_OMP_LIB} OpenMP::OpenMP_CXX MPI::MPI_CXX)
  target_include_directories(heffte_mpi_2d PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../common)

  add_executable(heffte_mpi_3d heffte_mpi_3d.cpp)
  target_link_libraries(heffte_mpi_3d Heffte::Heffte PkgConfig::FFTW
                        ${FFTW_OMP_LIB} OpenMP::OpenMP_CXX MPI::MPI_CXX)
  target_include_directories(heffte_mpi_3d PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../common)
else()
  message(FATAL_ERROR "heFFT was found without the FFTW backend (Heffte_ENABLE_FFTW=ON)")
endif()

cmake_minimum_required(VERSION 3.23)

project(HPXFFTTests LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
  find_package(HPXFFT REQUIRED)
  enable_testing()
endif()

include(FetchContent)

FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG v3.8.0)

FetchContent_MakeAvailable(Catch2)

set(HPXFFT_TEST_DIR "${CMAKE_CURRENT_LIST_DIR}")

# One Catch2 program per source file; the tests run in the test directory. C++20
# comes with HPXFFT::hpxfft (its interface requires cxx_std_20)
function(add_hpxfft_test name source)
  add_executable(${name} ${source})
  target_link_libraries(
    ${name}
    PRIVATE HPXFFT::hpxfft Catch2::Catch2WithMain
    PUBLIC HPX::hpx)
  add_test(
    NAME ${name}
    COMMAND ${name}
    WORKING_DIRECTORY "${HPXFFT_TEST_DIR}")
endfunction()

# unit/: utilities and vector types, shared/: the shared memory classes,
# distributed/: the distributed classes
add_subdirectory(unit)
add_subdirectory(shared)
add_subdirectory(distributed)

# GPU (cuFFT) tests, when the installed HPXFFT has the cuFFT backend
if(HPXFFT_WITH_CUDA)
  find_package(CUDAToolkit 12.4 REQUIRED)
  add_subdirectory(gpu)
endif()

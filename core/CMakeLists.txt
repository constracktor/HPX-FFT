set(SOURCE_FILES
    src/2D/shared/loop.cpp
    src/2D/shared/sync.cpp
    src/2D/shared/opt.cpp
    src/2D/shared/naive.cpp
    src/2D/shared/agas.cpp
    src/2D/distributed/loop.cpp
    src/2D/distributed/agas.cpp
    src/3D/shared/shared_base.cpp
    src/3D/shared/loop.cpp
    src/3D/shared/naive.cpp
    src/3D/shared/sync.cpp
    src/util/adapter_fftw.cpp
    src/util/strided_columns.cpp
    src/util/create_dir.cpp
    src/util/fftw_wisdom.cpp
    src/3D/distributed/loop_slab.cpp
    src/3D/distributed/loop_pencil.cpp)

if(HPXFFT_WITH_CUDA)
  list(
    APPEND
    SOURCE_FILES
    src/util/adapter_cufft.cpp
    src/util/cuda_polling.cpp
    src/util/gpu_kernels.cu
    src/util/device_mailbox.cu
    src/2D/shared/loop_gpu.cpp
    src/2D/distributed/loop_gpu.cu
    src/3D/shared/loop_gpu.cpp
    src/3D/distributed/loop_slab_gpu.cu
    src/3D/distributed/loop_pencil_gpu.cu)
endif()

add_library(hpxfft STATIC ${SOURCE_FILES})

# Add them as PRIVATE sources here so they show up in project files Can't use
# PUBLIC etc., see: https://stackoverflow.com/a/62465051. The headers are
# installed by install(DIRECTORY) below; this list (2D/, 3D/, util/) only serves
# the IDE.
file(GLOB_RECURSE header_files CONFIGURE_DEPENDS include/hpxfft/*.hpp)
target_sources(hpxfft PRIVATE ${header_files})

# Link HPX
target_link_libraries(hpxfft PUBLIC HPX::hpx)
# Link FFTW backend
target_link_libraries(hpxfft PUBLIC PkgConfig::FFTW)

if(HPXFFT_WITH_CUDA)
  # cuFFT backend: the .cu files are compiled by nvcc (the kernels, and the
  # distributed GPU classes and the mailbox, which need nvcc for the Thrust
  # device vectors of HPX), the other sources by the host compiler. The
  # architectures come from CMAKE_CUDA_ARCHITECTURES (default 80, set in the
  # root CMakeLists.txt).
  target_link_libraries(hpxfft PUBLIC CUDA::cufft CUDA::cudart)
  target_compile_definitions(hpxfft PUBLIC HPXFFT_HAVE_CUDA)
  set_property(TARGET hpxfft PROPERTY CUDA_STANDARD 20)
  set_property(TARGET hpxfft PROPERTY CUDA_SEPARABLE_COMPILATION OFF)
endif()

# Include directories
target_include_directories(
  hpxfft PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/core/include>")

target_compile_features(hpxfft PUBLIC cxx_std_20)

# Turn on PIC for shared libraries
set_property(TARGET hpxfft PROPERTY POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_SKIP_INSTALL_RULES)
  # We need to manually install those into CMAKE_INSTALL_INCLUDEDIR. Below
  # install(TARGETS ...) only setups the paths for the exported targets.
  install(
    DIRECTORY ${PROJECT_SOURCE_DIR}/core/include/
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    COMPONENT Development)

  install(
    TARGETS hpxfft
    EXPORT HPXFFTTargets
    RUNTIME COMPONENT Runtime
    LIBRARY COMPONENT Runtime NAMELINK_COMPONENT Development
    ARCHIVE COMPONENT Development
    INCLUDES
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
endif()

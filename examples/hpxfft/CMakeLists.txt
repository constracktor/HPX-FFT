cmake_minimum_required(VERSION 3.23)
project(hpxfft_examples CXX)

find_package(HPXFFT REQUIRED)

# 2D shared examples
add_executable(hpxfft_shared_loop_2d shared_loop_2d.cpp)
target_link_libraries(hpxfft_shared_loop_2d PRIVATE HPXFFT::hpxfft)

add_executable(hpxfft_shared_sync_2d shared_sync_2d.cpp)
target_link_libraries(hpxfft_shared_sync_2d PRIVATE HPXFFT::hpxfft)

add_executable(hpxfft_shared_opt_2d shared_opt_2d.cpp)
target_link_libraries(hpxfft_shared_opt_2d PRIVATE HPXFFT::hpxfft)

add_executable(hpxfft_shared_naive_2d shared_naive_2d.cpp)
target_link_libraries(hpxfft_shared_naive_2d PRIVATE HPXFFT::hpxfft)

add_executable(hpxfft_shared_agas_2d shared_agas_2d.cpp)
target_link_libraries(hpxfft_shared_agas_2d PRIVATE HPXFFT::hpxfft)

# 2D distributed examples
add_executable(hpxfft_distributed_loop_2d distributed_loop_2d.cpp)
target_link_libraries(hpxfft_distributed_loop_2d PRIVATE HPXFFT::hpxfft)

add_executable(hpxfft_distributed_agas_2d distributed_agas_2d.cpp)
target_link_libraries(hpxfft_distributed_agas_2d PRIVATE HPXFFT::hpxfft)

# 3D shared example
add_executable(hpxfft_shared_loop_3d shared_loop_3d.cpp)
target_link_libraries(hpxfft_shared_loop_3d PRIVATE HPXFFT::hpxfft)

add_executable(hpxfft_shared_naive_3d shared_naive_3d.cpp)
target_link_libraries(hpxfft_shared_naive_3d PRIVATE HPXFFT::hpxfft)

add_executable(hpxfft_shared_sync_3d shared_sync_3d.cpp)
target_link_libraries(hpxfft_shared_sync_3d PRIVATE HPXFFT::hpxfft)

# 3D distributed examples
add_executable(hpxfft_distributed_loop_3d_pencil distributed_loop_3d_pencil.cpp)
target_link_libraries(hpxfft_distributed_loop_3d_pencil PRIVATE HPXFFT::hpxfft)

add_executable(hpxfft_distributed_loop_3d_slab distributed_loop_3d_slab.cpp)
target_link_libraries(hpxfft_distributed_loop_3d_slab PRIVATE HPXFFT::hpxfft)

# GPU examples (cuFFT), when the installed HPXFFT has the cuFFT backend
if(HPXFFT_WITH_CUDA)
  add_executable(hpxfft_shared_loop_gpu_2d shared_loop_gpu_2d.cpp)
  target_link_libraries(hpxfft_shared_loop_gpu_2d PRIVATE HPXFFT::hpxfft)

  add_executable(hpxfft_distributed_loop_gpu_2d distributed_loop_gpu_2d.cpp)
  target_link_libraries(hpxfft_distributed_loop_gpu_2d PRIVATE HPXFFT::hpxfft)

  add_executable(hpxfft_shared_loop_gpu_3d shared_loop_gpu_3d.cpp)
  target_link_libraries(hpxfft_shared_loop_gpu_3d PRIVATE HPXFFT::hpxfft)

  add_executable(hpxfft_distributed_loop_gpu_3d_slab
                 distributed_loop_gpu_3d_slab.cpp)
  target_link_libraries(hpxfft_distributed_loop_gpu_3d_slab
                        PRIVATE HPXFFT::hpxfft)

  add_executable(hpxfft_distributed_loop_gpu_3d_pencil
                 distributed_loop_gpu_3d_pencil.cpp)
  target_link_libraries(hpxfft_distributed_loop_gpu_3d_pencil
                        PRIVATE HPXFFT::hpxfft)
endif()

# device-resident 2D GPU example (the data stays in a device buffer of the
# program; nvcc for its fill kernel, with the architectures of hpxfft)
if(HPXFFT_WITH_CUDA)
  add_executable(hpxfft_distributed_loop_gpu_2d_device
                 distributed_loop_gpu_2d_device.cu)
  target_link_libraries(hpxfft_distributed_loop_gpu_2d_device
                        PRIVATE HPXFFT::hpxfft)
  set_target_properties(hpxfft_distributed_loop_gpu_2d_device
                        PROPERTIES CUDA_STANDARD 20)
  if(HPXFFT_CUDA_ARCHITECTURES)
    set_target_properties(
      hpxfft_distributed_loop_gpu_2d_device
      PROPERTIES CUDA_ARCHITECTURES "${HPXFFT_CUDA_ARCHITECTURES}")
  endif()
endif()

# device-resident 3D GPU examples, slab and pencil decomposition (one source)
if(HPXFFT_WITH_CUDA)
  foreach(decomposition slab pencil)
    set(target hpxfft_distributed_loop_gpu_3d_${decomposition}_device)
    add_executable(${target} distributed_loop_gpu_3d_device.cu)
    target_link_libraries(${target} PRIVATE HPXFFT::hpxfft)
    set_target_properties(${target} PROPERTIES CUDA_STANDARD 20)
    if(decomposition STREQUAL "pencil")
      target_compile_definitions(${target} PRIVATE HPXFFT_EXAMPLE_PENCIL)
    endif()
    if(HPXFFT_CUDA_ARCHITECTURES)
      set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES
                                                 "${HPXFFT_CUDA_ARCHITECTURES}")
    endif()
  endforeach()
endif()

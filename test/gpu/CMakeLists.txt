# GPU (cuFFT) tests: built only for an HPXFFT with the cuFFT backend. They are
# labelled "gpu" and skip themselves when the machine has no CUDA device (ctest
# reports them as skipped).
foreach(name gpu_kernels cufft_adapter shared_loop_gpu_2d shared_loop_gpu_3d)
  add_hpxfft_test(test_${name} test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE CUDA::cudart)
  set_tests_properties(test_${name} PROPERTIES LABELS gpu SKIP_RETURN_CODE 4)
endforeach()

# the distributed GPU loop on several localities (one process per locality, one
# GPU each when the node has enough GPUs, otherwise the localities share them)
add_executable(test_distributed_gpu_2d test_distributed_gpu_2d.cpp)
target_link_libraries(
  test_distributed_gpu_2d
  PRIVATE HPXFFT::hpxfft CUDA::cudart
  PUBLIC HPX::hpx)

function(add_gpu_distributed_test name localities)
  add_test(NAME ${name}
           COMMAND ${CMAKE_CURRENT_LIST_DIR}/run_gpu_localities.sh
                   ${localities} $<TARGET_FILE:test_distributed_gpu_2d> ${ARGN})
  set_tests_properties(
    ${name}
    PROPERTIES TIMEOUT
               200
               RESOURCE_LOCK
               hpx_ports
               LABELS
               gpu
               SKIP_RETURN_CODE
               4)
endfunction()

# case "nx,ny": ny / 2 + 1 (5, 5, 6, 8 here) need not be divisible by the number
# of localities
foreach(l 1 2 4)
  foreach(case "8,8" "8,10" "8,14" "40,37" "40,34")
    string(REPLACE "," ";" dims ${case})
    list(GET dims 0 nx)
    list(GET dims 1 ny)
    foreach(tr 0 1)
      add_gpu_distributed_test(
        gpu_dist_2d_L${l}_${nx}x${ny}_p2p_t${tr} ${l} --nx=${nx} --ny=${ny}
        --run=p2p --transposed=${tr})
    endforeach()
  endforeach()
endforeach()
# all_to_all needs at least three localities
foreach(case "12,9" "12,14")
  string(REPLACE "," ";" dims ${case})
  list(GET dims 0 nx)
  list(GET dims 1 ny)
  foreach(tr 0 1)
    add_gpu_distributed_test(
      gpu_dist_2d_L3_${nx}x${ny}_all_to_all_t${tr} 3 --nx=${nx} --ny=${ny}
      --run=all_to_all --transposed=${tr})
  endforeach()
endforeach()
add_gpu_distributed_test(gpu_dist_2d_L4_40x37_all_to_all_t0 4 --nx=40 --ny=37
                         --run=all_to_all --transposed=0)
# rejected on every locality: unknown flag, all_to_all below three localities
add_gpu_distributed_test(gpu_dist_reject_unknown_flag 2 --nx=8 --ny=6
                         --run=scatter --expect_throw=1)
add_gpu_distributed_test(gpu_dist_reject_all_to_all_L2 2 --nx=8 --ny=6
                         --run=all_to_all --expect_throw=1)

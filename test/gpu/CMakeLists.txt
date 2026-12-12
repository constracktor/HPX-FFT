# GPU (cuFFT) tests: built only for an HPXFFT with the cuFFT backend. They are
# labelled "gpu" and skip themselves when the machine has no CUDA device (ctest
# reports them as skipped).
foreach(name gpu_kernels gpu_util cuda_polling cufft_adapter shared_loop_gpu_2d
             shared_loop_gpu_3d)
  add_hpxfft_test(test_${name} test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE CUDA::cudart)
  set_tests_properties(test_${name} PROPERTIES LABELS gpu SKIP_RETURN_CODE 4)
endforeach()

# the rows of the GPU exchange: nvcc, for the Thrust vectors of HPX, with the
# architectures of hpxfft (the Thrust types it shares with hpxfft are in an ABI
# namespace that contains them)
add_hpxfft_test(test_device_exchange test_device_exchange.cu)
target_link_libraries(test_device_exchange PRIVATE CUDA::cudart)
set_target_properties(test_device_exchange PROPERTIES CUDA_STANDARD 20)
if(HPXFFT_CUDA_ARCHITECTURES)
  set_target_properties(
    test_device_exchange PROPERTIES CUDA_ARCHITECTURES
                                    "${HPXFFT_CUDA_ARCHITECTURES}")
endif()
set_tests_properties(test_device_exchange PROPERTIES LABELS gpu
                                                     SKIP_RETURN_CODE 4)

# the distributed GPU loops on several localities (one process per locality, one
# GPU each when the node has enough GPUs, otherwise the localities share them)
foreach(name distributed_gpu_2d distributed_gpu_3d_slab
             distributed_gpu_3d_pencil)
  add_executable(test_${name} test_${name}.cpp)
  target_link_libraries(
    test_${name}
    PRIVATE HPXFFT::hpxfft CUDA::cudart
    PUBLIC HPX::hpx)
endforeach()

# test name, test program, localities, then the arguments of the program
function(add_gpu_distributed_test name program localities)
  add_test(NAME ${name} COMMAND ${CMAKE_CURRENT_LIST_DIR}/run_gpu_localities.sh
                                ${localities} $<TARGET_FILE:${program}> ${ARGN})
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

# 2D, case "nx,ny": ny / 2 + 1 (5, 5, 6, 8 here) need not be divisible by the
# number of localities
foreach(l 1 2 4)
  foreach(case "8,8" "8,10" "8,14" "40,37" "40,34")
    string(REPLACE "," ";" dims ${case})
    list(GET dims 0 nx)
    list(GET dims 1 ny)
    foreach(tr 0 1)
      add_gpu_distributed_test(
        gpu_dist_2d_L${l}_${nx}x${ny}_p2p_t${tr}
        test_distributed_gpu_2d
        ${l}
        --nx=${nx}
        --ny=${ny}
        --run=p2p
        --transposed=${tr})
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
      gpu_dist_2d_L3_${nx}x${ny}_all_to_all_t${tr}
      test_distributed_gpu_2d
      3
      --nx=${nx}
      --ny=${ny}
      --run=all_to_all
      --transposed=${tr})
  endforeach()
endforeach()
add_gpu_distributed_test(
  gpu_dist_2d_L4_40x37_all_to_all_t0
  test_distributed_gpu_2d
  4
  --nx=40
  --ny=37
  --run=all_to_all
  --transposed=0)
# rejected on every locality (std::invalid_argument with --expect_what in its
# message): unknown flag, all_to_all below three localities
add_gpu_distributed_test(
  gpu_dist_2d_reject_unknown_flag
  test_distributed_gpu_2d
  2
  --nx=8
  --ny=6
  --run=scatter
  --expect_throw=1
  --expect_what=Unsupported)
# an odd row length is not a whole number of complex values
add_gpu_distributed_test(
  gpu_dist_2d_reject_odd_row
  test_distributed_gpu_2d
  2
  --nx=8
  --ny=10
  --odd_row=1
  --expect_throw=1
  --expect_what=even)
add_gpu_distributed_test(
  gpu_dist_2d_reject_all_to_all_L2
  test_distributed_gpu_2d
  2
  --nx=8
  --ny=6
  --run=all_to_all
  --expect_throw=1
  --expect_what=three)

# 3D slab, case "nx,ny,nz": uneven y blocks (13, 7, 6 rows), odd and even nz
foreach(l 1 2 3 4)
  foreach(case "12,12,10" "12,13,10" "12,7,9" "12,6,8")
    string(REPLACE "," ";" dims ${case})
    list(GET dims 0 nx)
    list(GET dims 1 ny)
    list(GET dims 2 nz)
    foreach(tr 0 1)
      add_gpu_distributed_test(
        gpu_dist_3d_slab_L${l}_${nx}x${ny}x${nz}_p2p_t${tr}
        test_distributed_gpu_3d_slab
        ${l}
        --nx=${nx}
        --ny=${ny}
        --nz=${nz}
        --run=p2p
        --transposed=${tr})
    endforeach()
  endforeach()
endforeach()
foreach(case "12,13,10" "12,7,9")
  string(REPLACE "," ";" dims ${case})
  list(GET dims 0 nx)
  list(GET dims 1 ny)
  list(GET dims 2 nz)
  foreach(tr 0 1)
    add_gpu_distributed_test(
      gpu_dist_3d_slab_L3_${nx}x${ny}x${nz}_all_to_all_t${tr}
      test_distributed_gpu_3d_slab
      3
      --nx=${nx}
      --ny=${ny}
      --nz=${nz}
      --run=all_to_all
      --transposed=${tr})
  endforeach()
endforeach()
add_gpu_distributed_test(
  gpu_dist_3d_slab_L4_40x37x30_p2p_t0
  test_distributed_gpu_3d_slab
  4
  --nx=40
  --ny=37
  --nz=30
  --run=p2p
  --transposed=0)
add_gpu_distributed_test(
  gpu_dist_3d_slab_reject_all_to_all_L2
  test_distributed_gpu_3d_slab
  2
  --nx=8
  --ny=6
  --nz=10
  --run=all_to_all
  --expect_throw=1
  --expect_what=three)

# 3D pencil on 1, 4, 9 localities (q = 1, 2, 3 per direction), case "nx,ny,nz":
# nx and ny divisible by q, uneven z blocks
foreach(l 1 4 9)
  foreach(case "12,12,10" "12,12,8" "12,12,13" "12,12,4")
    string(REPLACE "," ";" dims ${case})
    list(GET dims 0 nx)
    list(GET dims 1 ny)
    list(GET dims 2 nz)
    foreach(tr 0 1)
      add_gpu_distributed_test(
        gpu_dist_3d_pencil_L${l}_${nx}x${ny}x${nz}_p2p_t${tr}
        test_distributed_gpu_3d_pencil
        ${l}
        --nx=${nx}
        --ny=${ny}
        --nz=${nz}
        --run=p2p
        --transposed=${tr})
    endforeach()
  endforeach()
endforeach()
# all_to_all within the groups needs q >= 3 (9 localities)
foreach(tr 0 1)
  add_gpu_distributed_test(
    gpu_dist_3d_pencil_L9_12x12x10_all_to_all_t${tr}
    test_distributed_gpu_3d_pencil
    9
    --nx=12
    --ny=12
    --nz=10
    --run=all_to_all
    --transposed=${tr})
endforeach()
# rejected on every locality: not a square number of localities, all_to_all with
# q < 3
add_gpu_distributed_test(
  gpu_dist_3d_pencil_reject_not_square
  test_distributed_gpu_3d_pencil
  2
  --nx=8
  --ny=8
  --nz=10
  --expect_throw=1
  --expect_what=square)
add_gpu_distributed_test(
  gpu_dist_3d_pencil_reject_all_to_all_L4
  test_distributed_gpu_3d_pencil
  4
  --nx=8
  --ny=8
  --nz=10
  --run=all_to_all
  --expect_throw=1
  --expect_what=three)

# the "mailbox" exchange (plain action deposits the rows in a mailbox of the
# destination, no channel communicator): 2D, 3D slab and pencil, also with 2
# localities; the pencil groups are not consecutive localities
foreach(l 1 2 4)
  foreach(tr 0 1)
    add_gpu_distributed_test(
      gpu_dist_2d_L${l}_40x37_mailbox_t${tr}
      test_distributed_gpu_2d
      ${l}
      --nx=40
      --ny=37
      --run=mailbox
      --transposed=${tr})
    add_gpu_distributed_test(
      gpu_dist_3d_slab_L${l}_12x13x10_mailbox_t${tr}
      test_distributed_gpu_3d_slab
      ${l}
      --nx=12
      --ny=13
      --nz=10
      --run=mailbox
      --transposed=${tr})
  endforeach()
endforeach()
foreach(l 4 9)
  foreach(tr 0 1)
    add_gpu_distributed_test(
      gpu_dist_3d_pencil_L${l}_12x12x13_mailbox_t${tr}
      test_distributed_gpu_3d_pencil
      ${l}
      --nx=12
      --ny=12
      --nz=13
      --run=mailbox
      --transposed=${tr})
  endforeach()
endforeach()

# the barrier after the upload (set_synchronize_after_upload): 2D, 3D slab and
# pencil
add_gpu_distributed_test(
  gpu_dist_2d_L2_40x37_mailbox_sync
  test_distributed_gpu_2d
  2
  --nx=40
  --ny=37
  --run=mailbox
  --sync=1)
add_gpu_distributed_test(
  gpu_dist_2d_L4_40x37_p2p_sync_t1
  test_distributed_gpu_2d
  4
  --nx=40
  --ny=37
  --run=p2p
  --transposed=1
  --sync=1)
add_gpu_distributed_test(
  gpu_dist_3d_slab_L4_12x13x10_mailbox_sync
  test_distributed_gpu_3d_slab
  4
  --nx=12
  --ny=13
  --nz=10
  --run=mailbox
  --sync=1)
add_gpu_distributed_test(
  gpu_dist_3d_pencil_L4_12x12x13_mailbox_sync
  test_distributed_gpu_3d_pencil
  4
  --nx=12
  --ny=12
  --nz=13
  --run=mailbox
  --sync=1)

# two objects with overlapping lifetimes: the first one is destroyed before the
# transform of the second one
add_gpu_distributed_test(
  gpu_dist_2d_L2_40x37_p2p_overlap
  test_distributed_gpu_2d
  2
  --nx=40
  --ny=37
  --run=p2p
  --overlap=1)

# repeated initialize + transform on the same object: the host buffers are page-
# locked only during a transform, the result (not transposed: the input buffer
# itself) can be freed or passed back as the next input
foreach(tr 0 1)
  add_gpu_distributed_test(
    gpu_dist_2d_L2_40x37_mailbox_repeat_t${tr}
    test_distributed_gpu_2d
    2
    --nx=40
    --ny=37
    --run=mailbox
    --transposed=${tr}
    --repeat=4)
endforeach()

# the exchange of one locality fails before it sends (test hook): with the
# mailbox exchange the failure markers stop every peer with an error (no hang
# until the launcher's timeout); in the pencil also the other group of the
# failed locality
foreach(case "2;1;0" "4;2;0" "4;0;1")
  list(GET case 0 l)
  list(GET case 1 failing)
  list(GET case 2 tr)
  add_gpu_distributed_test(
    gpu_dist_2d_L${l}_40x37_mailbox_fail${failing}_t${tr}
    test_distributed_gpu_2d
    ${l}
    --nx=40
    --ny=37
    --run=mailbox
    --transposed=${tr}
    --fail_locality=${failing})
endforeach()
foreach(case "4;1" "9;4")
  list(GET case 0 l)
  list(GET case 1 failing)
  add_gpu_distributed_test(
    gpu_dist_3d_pencil_L${l}_12x12x13_mailbox_fail${failing}
    test_distributed_gpu_3d_pencil
    ${l}
    --nx=12
    --ny=12
    --nz=13
    --run=mailbox
    --fail_locality=${failing})
endforeach()

# every locality sees all GPUs of the node and runs on one other than device 0
# (the device current on the worker threads at first): the classes must make
# their device current again after every wait, on whatever worker thread the
# transform resumes
function(add_gpu_all_devices_test name program localities)
  add_gpu_distributed_test(${name} ${program} ${localities} ${ARGN}
                           --high_device=1)
  set_property(TEST ${name} PROPERTY ENVIRONMENT HPXFFT_TEST_ALL_GPUS=1)
endfunction()
add_gpu_all_devices_test(
  gpu_dist_2d_L2_40x37_p2p_alldev
  test_distributed_gpu_2d
  2
  --nx=40
  --ny=37
  --run=p2p
  --sync=1)
add_gpu_all_devices_test(
  gpu_dist_2d_L2_40x37_mailbox_alldev test_distributed_gpu_2d 2 --nx=40 --ny=37
  --run=mailbox)
add_gpu_all_devices_test(
  gpu_dist_3d_slab_L2_12x13x10_p2p_alldev
  test_distributed_gpu_3d_slab
  2
  --nx=12
  --ny=13
  --nz=10
  --run=p2p
  --sync=1)
add_gpu_all_devices_test(
  gpu_dist_3d_pencil_L4_12x12x13_p2p_alldev
  test_distributed_gpu_3d_pencil
  4
  --nx=12
  --ny=12
  --nz=13
  --run=p2p
  --sync=1)
# all_to_all: rows HPX received on another device are copied over first
add_gpu_all_devices_test(
  gpu_dist_2d_L3_12x14_all_to_all_alldev test_distributed_gpu_2d 3 --nx=12
  --ny=14 --run=all_to_all)
add_gpu_all_devices_test(
  gpu_dist_3d_slab_L3_12x13x10_all_to_all_alldev
  test_distributed_gpu_3d_slab
  3
  --nx=12
  --ny=13
  --nz=10
  --run=all_to_all)

# the device-resident API of the 2D class (fft_2d_r2c_device on a buffer of the
# caller), see the head of test_distributed_gpu_2d_device.cu for the modes.
# nvcc: the caller's kernels of the stream case
add_executable(test_distributed_gpu_2d_device test_distributed_gpu_2d_device.cu)
target_link_libraries(
  test_distributed_gpu_2d_device
  PRIVATE HPXFFT::hpxfft CUDA::cudart
  PUBLIC HPX::hpx)
set_target_properties(test_distributed_gpu_2d_device PROPERTIES CUDA_STANDARD
                                                                20)
if(HPXFFT_CUDA_ARCHITECTURES)
  set_target_properties(
    test_distributed_gpu_2d_device PROPERTIES CUDA_ARCHITECTURES
                                              "${HPXFFT_CUDA_ARCHITECTURES}")
endif()
# device API against the host API (bitwise), uneven splits: 40x37 (19 y
# frequencies), 8x14 (8)
foreach(l 1 2 4)
  foreach(case "40,37" "8,14")
    string(REPLACE "," ";" dims ${case})
    list(GET dims 0 nx)
    list(GET dims 1 ny)
    foreach(tr 0 1)
      add_gpu_distributed_test(
        gpu_dev_2d_L${l}_${nx}x${ny}_mailbox_t${tr}_equal
        test_distributed_gpu_2d_device
        ${l}
        --nx=${nx}
        --ny=${ny}
        --run=mailbox
        --transposed=${tr}
        --mode=equal)
    endforeach()
  endforeach()
  foreach(tr 0 1)
    add_gpu_distributed_test(
      gpu_dev_2d_L${l}_40x37_p2p_t${tr}_equal
      test_distributed_gpu_2d_device
      ${l}
      --nx=40
      --ny=37
      --run=p2p
      --transposed=${tr}
      --mode=equal)
    # a stream of the caller with kernels before and after the transform
    add_gpu_distributed_test(
      gpu_dev_2d_L${l}_40x37_mailbox_t${tr}_stream
      test_distributed_gpu_2d_device
      ${l}
      --nx=40
      --ny=37
      --run=mailbox
      --transposed=${tr}
      --mode=stream)
  endforeach()
endforeach()
# repeated transforms on one object (exchange epochs) in every exchange mode
foreach(case "2;mailbox;40" "4;mailbox;40" "2;p2p;40" "4;p2p;40"
             "3;all_to_all;39" "4;all_to_all;40")
  list(GET case 0 l)
  list(GET case 1 run)
  list(GET case 2 nx)
  foreach(tr 0 1)
    add_gpu_distributed_test(
      gpu_dev_2d_L${l}_${nx}x37_${run}_t${tr}_reuse
      test_distributed_gpu_2d_device
      ${l}
      --nx=${nx}
      --ny=37
      --run=${run}
      --transposed=${tr}
      --mode=reuse)
  endforeach()
endforeach()
foreach(tr 0 1)
  add_gpu_distributed_test(
    gpu_dev_2d_L3_12x14_all_to_all_t${tr}_equal
    test_distributed_gpu_2d_device
    3
    --nx=12
    --ny=14
    --run=all_to_all
    --transposed=${tr}
    --mode=equal)
endforeach()
# no device buffer of the size of the data besides the caller's: the memory pool
# of the process (also its high-water mark during the transforms), and the free
# memory of the device for plain allocations (not checked when localities share
# a GPU: the free memory counts the other ones too). Large enough for the free
# memory, checked against the host API
foreach(l 1 2)
  foreach(tr 0 1)
    add_gpu_distributed_test(
      gpu_dev_2d_L${l}_2048x2048_mailbox_t${tr}_inplace
      test_distributed_gpu_2d_device
      ${l}
      --nx=2048
      --ny=2048
      --run=mailbox
      --transposed=${tr}
      --mode=inplace)
  endforeach()
endforeach()
# nullptr stream: the internal stream, not the legacy default stream. One
# locality only: when HPX stages device rows through the host (the TCP
# parcelport of these tests) it copies them with thrust::copy on the legacy
# default stream, so the exchange itself waits for work there
add_gpu_distributed_test(
  gpu_dev_2d_L1_40x37_mailbox_null_stream
  test_distributed_gpu_2d_device
  1
  --nx=40
  --ny=37
  --run=mailbox
  --transposed=1
  --mode=null_stream)
# rejected buffers (std::invalid_argument with --expect_what in its message on
# every locality; mailbox: the transform failed, the object works again after a
# new initialize; p2p: nothing was sent, the object stays usable): too small for
# the transposed block, managed memory, memory of another GPU (needs two visible
# GPUs, skipped with one)
add_gpu_distributed_test(
  gpu_dev_2d_L2_40x37_reject_capacity
  test_distributed_gpu_2d_device
  2
  --nx=40
  --ny=37
  --run=mailbox
  --transposed=1
  --mode=capacity
  --expect_what=capacity)
add_gpu_distributed_test(
  gpu_dev_2d_L2_40x37_reject_managed
  test_distributed_gpu_2d_device
  2
  --nx=40
  --ny=37
  --run=mailbox
  --mode=managed
  --expect_what=managed)
add_gpu_distributed_test(
  gpu_dev_2d_L2_40x37_reject_wrong_device
  test_distributed_gpu_2d_device
  2
  --nx=40
  --ny=37
  --run=mailbox
  --mode=wrong_device
  --expect_what=device)
set_property(TEST gpu_dev_2d_L2_40x37_reject_wrong_device
             PROPERTY ENVIRONMENT HPXFFT_TEST_ALL_GPUS=1)
# a buffer 8 bytes past a cudaMalloc base (not 16 byte aligned), the stream
# cudaStreamPerThread
foreach(case "misaligned;aligned" "per_thread_stream;cudaStreamPerThread")
  list(GET case 0 mode)
  list(GET case 1 expect)
  add_gpu_distributed_test(
    gpu_dev_2d_L2_40x37_reject_${mode}
    test_distributed_gpu_2d_device
    2
    --nx=40
    --ny=37
    --run=mailbox
    --mode=${mode}
    --expect_what=${expect})
endforeach()
add_gpu_distributed_test(
  gpu_dev_2d_L2_40x37_p2p_reject_capacity
  test_distributed_gpu_2d_device
  2
  --nx=40
  --ny=37
  --run=p2p
  --transposed=1
  --mode=capacity
  --expect_what=capacity)
# a locality without a block of the output (ny / 2 + 1 = 3 y frequencies on 4
# localities): rejected by the shape-only initialize on every locality
add_gpu_distributed_test(
  gpu_dev_2d_L4_8x4_reject_shape
  test_distributed_gpu_2d_device
  4
  --nx=8
  --ny=4
  --run=mailbox
  --mode=reject_shape
  --expect_what=smaller)
# a transform and an initialize while a transform of the object runs: rejected
add_gpu_distributed_test(
  gpu_dev_2d_L2_40x37_mailbox_concurrent
  test_distributed_gpu_2d_device
  2
  --nx=40
  --ny=37
  --run=mailbox
  --mode=concurrent)
# one locality fails after its exchanges finished (test hook): its peers
# complete the transform and end the next one with its error instead of waiting
# for it
foreach(case "2;1" "4;2")
  list(GET case 0 l)
  list(GET case 1 failing)
  add_gpu_distributed_test(
    gpu_dev_2d_L${l}_40x37_mailbox_fail_after${failing}
    test_distributed_gpu_2d_device
    ${l}
    --nx=40
    --ny=37
    --run=mailbox
    --mode=fail_after
    --fail_locality=${failing})
endforeach()
# only one locality rejects its buffer: with the mailbox exchange its peers end
# their transform with its error instead of waiting for its rows
foreach(case "2;0" "4;2")
  list(GET case 0 l)
  list(GET case 1 failing)
  add_gpu_distributed_test(
    gpu_dev_2d_L${l}_40x37_mailbox_reject_one${failing}
    test_distributed_gpu_2d_device
    ${l}
    --nx=40
    --ny=37
    --run=mailbox
    --mode=reject_one
    --fail_locality=${failing}
    --expect_what=capacity)
endforeach()

# the device-resident API of the 3D classes (fft_3d_r2c_device of loop_gpu::slab
# and loop_gpu::pencil, --dim=slab | pencil), see the head of
# test_distributed_gpu_3d_device.cu for the modes
add_executable(test_distributed_gpu_3d_device test_distributed_gpu_3d_device.cu)
target_link_libraries(
  test_distributed_gpu_3d_device
  PRIVATE HPXFFT::hpxfft CUDA::cudart
  PUBLIC HPX::hpx)
set_target_properties(test_distributed_gpu_3d_device PROPERTIES CUDA_STANDARD
                                                                20)
if(HPXFFT_CUDA_ARCHITECTURES)
  set_target_properties(
    test_distributed_gpu_3d_device PROPERTIES CUDA_ARCHITECTURES
                                              "${HPXFFT_CUDA_ARCHITECTURES}")
endif()
# test name, localities, then the arguments of the program
function(add_gpu_device_3d_test name localities)
  add_gpu_distributed_test(${name} test_distributed_gpu_3d_device ${localities}
                           ${ARGN})
endfunction()
# slab: device API against the host API (bitwise), uneven y blocks: 12x13x10,
# 40x37x30; a stream of the caller with kernels before and after the transform
foreach(l 1 2 4)
  foreach(tr 0 1)
    foreach(case "12,13,10" "40,37,30")
      string(REPLACE "," ";" dims ${case})
      list(GET dims 0 nx)
      list(GET dims 1 ny)
      list(GET dims 2 nz)
      add_gpu_device_3d_test(
        gpu_dev_3d_slab_L${l}_${nx}x${ny}x${nz}_mailbox_t${tr}_equal
        ${l}
        --dim=slab
        --nx=${nx}
        --ny=${ny}
        --nz=${nz}
        --run=mailbox
        --transposed=${tr}
        --mode=equal)
    endforeach()
    add_gpu_device_3d_test(
      gpu_dev_3d_slab_L${l}_12x13x10_p2p_t${tr}_equal
      ${l}
      --dim=slab
      --nx=12
      --ny=13
      --nz=10
      --run=p2p
      --transposed=${tr}
      --mode=equal)
    add_gpu_device_3d_test(
      gpu_dev_3d_slab_L${l}_12x13x10_mailbox_t${tr}_stream
      ${l}
      --dim=slab
      --nx=12
      --ny=13
      --nz=10
      --run=mailbox
      --transposed=${tr}
      --mode=stream)
  endforeach()
endforeach()
# pencil on 1, 4, 9 localities (q = 1, 2, 3): uneven z blocks (nz / 2 + 1 = 7)
foreach(l 1 4 9)
  foreach(tr 0 1)
    add_gpu_device_3d_test(
      gpu_dev_3d_pencil_L${l}_12x12x13_mailbox_t${tr}_equal
      ${l}
      --dim=pencil
      --nx=12
      --ny=12
      --nz=13
      --run=mailbox
      --transposed=${tr}
      --mode=equal)
    add_gpu_device_3d_test(
      gpu_dev_3d_pencil_L${l}_12x12x13_mailbox_t${tr}_stream
      ${l}
      --dim=pencil
      --nx=12
      --ny=12
      --nz=13
      --run=mailbox
      --transposed=${tr}
      --mode=stream)
  endforeach()
endforeach()
foreach(tr 0 1)
  add_gpu_device_3d_test(
    gpu_dev_3d_pencil_L4_12x12x13_p2p_t${tr}_equal
    4
    --dim=pencil
    --nx=12
    --ny=12
    --nz=13
    --run=p2p
    --transposed=${tr}
    --mode=equal)
  # all_to_all: slab from three localities, pencil from q = 3
  add_gpu_device_3d_test(
    gpu_dev_3d_slab_L3_12x13x10_all_to_all_t${tr}_equal
    3
    --dim=slab
    --nx=12
    --ny=13
    --nz=10
    --run=all_to_all
    --transposed=${tr}
    --mode=equal)
  add_gpu_device_3d_test(
    gpu_dev_3d_pencil_L9_12x12x13_all_to_all_t${tr}_equal
    9
    --dim=pencil
    --nx=12
    --ny=12
    --nz=13
    --run=all_to_all
    --transposed=${tr}
    --mode=equal)
endforeach()
# repeated transforms on one object (exchange epochs, the transposed setting
# alternating) in every exchange mode
foreach(
  case
  "slab;2;mailbox"
  "slab;4;mailbox"
  "slab;2;p2p"
  "slab;4;p2p"
  "slab;3;all_to_all"
  "slab;4;all_to_all"
  "pencil;4;mailbox"
  "pencil;4;p2p"
  "pencil;9;mailbox"
  "pencil;9;all_to_all")
  list(GET case 0 dim)
  list(GET case 1 l)
  list(GET case 2 run)
  if(dim STREQUAL "slab")
    set(size --nx=12 --ny=13 --nz=10)
    set(size_name 12x13x10)
  else()
    set(size --nx=12 --ny=12 --nz=13)
    set(size_name 12x12x13)
  endif()
  foreach(tr 0 1)
    add_gpu_device_3d_test(
      gpu_dev_3d_${dim}_L${l}_${size_name}_${run}_t${tr}_reuse
      ${l}
      --dim=${dim}
      ${size}
      --run=${run}
      --transposed=${tr}
      --mode=reuse)
  endforeach()
endforeach()
# no device buffer of the size of the data besides the caller's (see the 2D
# cases)
foreach(tr 0 1)
  foreach(l 1 2)
    add_gpu_device_3d_test(
      gpu_dev_3d_slab_L${l}_128x128x128_mailbox_t${tr}_inplace
      ${l}
      --dim=slab
      --nx=128
      --ny=128
      --nz=128
      --run=mailbox
      --transposed=${tr}
      --mode=inplace)
  endforeach()
  add_gpu_device_3d_test(
    gpu_dev_3d_pencil_L1_128x128x128_mailbox_t${tr}_inplace
    1
    --dim=pencil
    --nx=128
    --ny=128
    --nz=128
    --run=mailbox
    --transposed=${tr}
    --mode=inplace)
endforeach()
# nullptr stream: the internal stream, not the legacy default stream (one
# locality only, see the 2D case: the TCP parcelport stages device rows with
# thrust::copy on the legacy default stream)
foreach(dim slab pencil)
  add_gpu_device_3d_test(
    gpu_dev_3d_${dim}_L1_12x12x13_mailbox_null_stream
    1
    --dim=${dim}
    --nx=12
    --ny=12
    --nz=13
    --run=mailbox
    --transposed=1
    --mode=null_stream)
endforeach()
# rejected buffers (std::invalid_argument with --expect_what in its message on
# every locality; mailbox: the object works again after a new initialize, p2p:
# it stays usable, see the 2D cases): too small for the transposed block (larger
# than the input on the first localities with these sizes), managed memory,
# memory of another GPU (needs two visible GPUs, skipped with one)
foreach(case "slab;2;12x13x10;--nx=12;--ny=13;--nz=10"
             "pencil;4;12x12x13;--nx=12;--ny=12;--nz=13")
  list(GET case 0 dim)
  list(GET case 1 l)
  list(GET case 2 size_name)
  list(SUBLIST case 3 3 size)
  add_gpu_device_3d_test(
    gpu_dev_3d_${dim}_L${l}_${size_name}_reject_capacity
    ${l}
    --dim=${dim}
    ${size}
    --run=mailbox
    --transposed=1
    --mode=capacity
    --expect_what=capacity)
  add_gpu_device_3d_test(
    gpu_dev_3d_${dim}_L${l}_${size_name}_reject_managed
    ${l}
    --dim=${dim}
    ${size}
    --run=mailbox
    --mode=managed
    --expect_what=managed)
  add_gpu_device_3d_test(
    gpu_dev_3d_${dim}_L${l}_${size_name}_reject_wrong_device
    ${l}
    --dim=${dim}
    ${size}
    --run=mailbox
    --mode=wrong_device
    --expect_what=device)
  set_property(TEST gpu_dev_3d_${dim}_L${l}_${size_name}_reject_wrong_device
               PROPERTY ENVIRONMENT HPXFFT_TEST_ALL_GPUS=1)
endforeach()
foreach(case "misaligned;aligned" "per_thread_stream;cudaStreamPerThread")
  list(GET case 0 mode)
  list(GET case 1 expect)
  add_gpu_device_3d_test(
    gpu_dev_3d_slab_L2_12x13x10_reject_${mode}
    2
    --dim=slab
    --nx=12
    --ny=13
    --nz=10
    --run=mailbox
    --mode=${mode}
    --expect_what=${expect})
  add_gpu_device_3d_test(
    gpu_dev_3d_pencil_L4_12x12x13_p2p_reject_${mode}
    4
    --dim=pencil
    --nx=12
    --ny=12
    --nz=13
    --run=p2p
    --mode=${mode}
    --expect_what=${expect})
endforeach()
add_gpu_device_3d_test(
  gpu_dev_3d_slab_L2_12x13x10_p2p_reject_capacity
  2
  --dim=slab
  --nx=12
  --ny=13
  --nz=10
  --run=p2p
  --transposed=1
  --mode=capacity
  --expect_what=capacity)
# only one locality rejects its buffer: its peers (in the pencil also the
# localities outside its groups) end their transform with its error
foreach(case "slab;4;1" "pencil;4;1" "pencil;9;4")
  list(GET case 0 dim)
  list(GET case 1 l)
  list(GET case 2 failing)
  if(dim STREQUAL "slab")
    set(size --nx=12 --ny=13 --nz=10)
    set(size_name 12x13x10)
  else()
    set(size --nx=12 --ny=12 --nz=13)
    set(size_name 12x12x13)
  endif()
  add_gpu_device_3d_test(
    gpu_dev_3d_${dim}_L${l}_${size_name}_mailbox_reject_one${failing}
    ${l}
    --dim=${dim}
    ${size}
    --run=mailbox
    --mode=reject_one
    --fail_locality=${failing}
    --expect_what=capacity)
endforeach()
add_gpu_device_3d_test(
  gpu_dev_3d_pencil_L4_12x12x13_mailbox_fail_after1
  4
  --dim=pencil
  --nx=12
  --ny=12
  --nz=13
  --run=mailbox
  --mode=fail_after
  --fail_locality=1)
# a locality without a block: slab with 3 y rows on 4 localities, pencil with nz
# / 2 + 1 = 2 z frequencies on q = 3: rejected by the shape-only initialize
add_gpu_device_3d_test(
  gpu_dev_3d_slab_L4_8x3x10_reject_shape
  4
  --dim=slab
  --nx=8
  --ny=3
  --nz=10
  --run=mailbox
  --mode=reject_shape
  --expect_what=smaller)
add_gpu_device_3d_test(
  gpu_dev_3d_pencil_L9_12x12x2_reject_shape
  9
  --dim=pencil
  --nx=12
  --ny=12
  --nz=2
  --run=mailbox
  --mode=reject_shape
  --expect_what=smaller)

# the distributed classes on one locality (Catch2) ...
foreach(name loop_2d agas_2d)
  add_hpxfft_test(test_distributed_${name} test_distributed_${name}.cpp)
endforeach()

# ... and on several localities (dist_* tests)
add_subdirectory(localities)

# shared memory classes: one Catch2 program per class
foreach(
  name
  naive_2d
  sync_2d
  opt_2d
  loop_2d
  agas_2d
  naive_3d
  sync_3d
  loop_3d)
  add_hpxfft_test(test_shared_${name} test_shared_${name}.cpp)
endforeach()

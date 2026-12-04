# utilities and vector types
foreach(name vector_2d vector_3d util_helpers fftw_wisdom create_dir)
  add_hpxfft_test(test_${name} test_${name}.cpp)
endforeach()

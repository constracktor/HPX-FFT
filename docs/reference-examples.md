# Reference examples: FFTW, P3DFFT++ and heFFT

The FFTW executables in `examples/fftw/build` are `fftw_omp_*`, `fftw_threads_*` (shared) and
`fftw_mpi_omp_*`, `fftw_mpi_threads_*` (distributed), each for `2d` and `3d`. `p3dfft_mpi_omp` (P3DFFT++, 3D) is built in
`examples/p3dfft/build` and `heffte_mpi_2d`, `heffte_mpi_3d` (heFFT) in `examples/heffte/build`. The headers they share
(`first_touch.hpp`) are in `examples/common`.
The `threads` variants take the same arguments as the `omp` variants.

Shared examples:
```
//            threads N_X N_Y  plan     header
./fftw_omp_2d   1      8  14 estimate    0
```
or
```
//            threads N_X N_Y N_Z  plan     header
./fftw_omp_3d   1      8  14  32 estimate    0
```

Distributed examples with srun or mpirun:
```
//              nodes ranks    prog       threads N_X N_Y    plan  header
srun --mpi=pmix -N 2  -n 4 fftw_mpi_omp_2d   4     8   14  estimate  0
               mpirun -n 4 fftw_mpi_omp_2d   4     8   14  estimate  0
```
or
```
//              nodes ranks    prog       threads N_X N_Y N_Z    plan  header
srun --mpi=pmix -N 2  -n 4 fftw_mpi_omp_3d   4     8   14 32   estimate  0
               mpirun -n 4 fftw_mpi_omp_3d   4     8   14 32   estimate  0
```
or with P3DFFT++ (`ndim` is the dimension of the process grid, 1 or 2)
```
//              nodes ranks    prog       threads N_X N_Y N_Z  ndim header
srun --mpi=pmix -N 2  -n 4 p3dfft_mpi_omp    4    512 512 512   2     1
```
or with heFFT (FFTW backend; in 3D `ndim` is optional: 1 slab, 2 pencil (default); 2D always uses slabs)
```
//              nodes ranks    prog       threads  N_X   N_Y        plan  header same_layout algorithm
srun --mpi=pmix -N 2  -n 96 heffte_mpi_2d    1    16384 16384    estimate  1       0        p2p_plined
//              nodes ranks    prog       threads N_X N_Y N_Z    plan  header ndim same_layout algorithm
srun --mpi=pmix -N 2  -n 96 heffte_mpi_3d    1    512 512 512 estimate  1     1     0        p2p_plined
```
`same_layout` (default 0): heFFT's result is transposed (split over Y), like `transposed_out` of HPX-FFT and
`FFTW_MPI_TRANSPOSED_OUT`; 1 adds the final reshape back to the layout of the input. `algorithm` is the heFFT reshape:
`alltoallv` (heFFT default), `alltoall`, `p2p_plined` or `p2p`. The default `MPI_Alltoallv` is erratic with Open MPI/UCX
for many ranks with small messages (8 nodes x 48 ranks, 512^3: 175-385 ms; `p2p_plined` 27 ms), so the benchmark
scripts use `p2p_plined` (`HEFFTE_ALGORITHM`).
The FFTW MPI examples (`fftw_mpi_omp_3d`, `fftw_mpi_threads_3d`) take an 8th argument `transposed_out` (after the
optional wisdom file, "" for none): 1 plans with `FFTW_MPI_TRANSPOSED_OUT`, one global transpose less; their runtimes go
to `runtimes_mpi_omp_3d_t.txt` / `runtimes_mpi_threads_3d_t.txt`.
heFFT has no separate 2D class (`fft2d_r2c` is `fft3d_r2c` on a box with one dimension of size 1), so the 2D example
uses `fft2d_r2c` with the input split over X like `fftw_mpi_omp_2d`.
heFFT is not multithreaded on the CPU: packing, unpacking and the MPI reshapes run on one thread per rank, only the
1D FFTs of FFTW use `threads` OpenMP threads. Run it with one rank per core and `threads = 1` (48 ranks per buran
node). heFFT plans FFTW with `FFTW_ESTIMATE` only, so other `plan` values print a note and run with `estimate`; no
wisdom is used. The runtimes go to `runtimes/runtimes_heffte_mpi_2d.txt` and `runtimes/runtimes_heffte_mpi_3d.txt`.

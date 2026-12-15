# Benchmarks

Compile the examples first and run the scripts from the repository root, e.g.
`./benchmark/shared_3D_benchmark.sh measure`. They pick the cluster by hostname (rostam1 with the buran partition, or
`BENCH_TARGET=nasrin` for the 128 core node nasrin0) and exit elsewhere. The shared scripts submit `sbatch` jobs that are not pinned to a node, the
distributed and message scripts call `srun` for every run. The jobs use the scripts in `benchmark/sbatch_scripts/`
and write the runtimes to `<shared|distributed|message>_benchmark_on_<partition>/`.

- `shared_3D_benchmark.sh estimate/measure`: strong, weak and problem size scaling of the 3D shared examples (and
  the slab example on one locality) against `fftw_{omp,threads,mpi_omp,mpi_threads}_3d`.
- `distributed_3D_benchmark.sh estimate/measure <run> <parcelport>`: strong scaling of slab (1 to 16 nodes) and pencil
  (1, 4, 9, 16 nodes) against FFTW MPI and P3DFFT++, weak scaling of slab against FFTW MPI; `<run>` is passed as
  `--run`.
- `message_3D_benchmark.sh <run> <parcelport>`: message size scaling of the slab example on two nodes.
- `shared_benchmark.sh`, `distributed_benchmark.sh`, `message_benchmark.sh`: the 2D counterparts (same arguments)
  with the `*_2d` examples. The 2D agas component needs an even `ny` with `ny / 2 + 1` divisible by the number of
  localities, so the run scripts use `ny = size - 2` (and `nx = size`) for `hpxfft_distributed_agas_2d`.

Notes on the run scripts:

- The distributed drivers also run the heFFT reference (`heffte_mpi_3d`, `heffte_mpi_2d`) when it was built, with one MPI
  rank per core (`HEFFTE_RANKS_PER_NODE`, default 48) because heFFT is not threaded; `run_heffte_{strong,weak}_distributed.sh`
  launch it. The 3D example runs as slab (`HEFFTE_NDIM=1`, default) in the strong and weak scaling runs; `distributed_3D_benchmark.sh`
  also runs the pencil (`run_heffte_pencil_strong_distributed.sh`) on 1, 4, 9, 16 nodes, in the same runtime file (`ndim` = 2). heFFT always plans with
  `FFTW_ESTIMATE`, so the plan flag is recorded as `estimate`.
  The reshape algorithm is `HEFFTE_ALGORITHM` (default `p2p_plined`) and `HEFFTE_SAME_LAYOUT=1` adds the final reshape to the
  input layout.
- `<parcelport>` is `tcp`, `mpi`, `lci`, `lcw`, `openshmem` or `gasnet`. `benchmark/parcelport.sh` builds the launcher and the HPX
  options for it: `srun --mpi=pmix` for the first four, as before; `oshrun` (OpenSHMEM) and `mpirun` (GASNet-EX ibv)
  for the others, each run inside its own `sbatch --wait` allocation (`benchmark/launch_in_allocation.sh`) because
  Open MPI has to start on the allocated nodes. `lcw` needs an HPX built with `HPX_WITH_PARCELPORT_LCW=ON`; `openshmem` and `gasnet` need the HPX with [PR 7519](https://github.com/TheHPXProject/hpx/pull/7519) and [PR 7655](https://github.com/TheHPXProject/hpx/pull/7655) and the
  examples built against it: source its `env.sh` (see [parcelports.md](parcelports.md)) before the benchmark script. `SMA_SYMMETRIC_SIZE` (default
  1G) and `GASNET_PHYSMEM_MAX` (default 167 GB) override the OpenSHMEM symmetric heap and the GASNet memory limit.
- `distributed_3D_benchmark.sh` runs 1 to 16 nodes (slab) and 1, 4, 9, 16 nodes (pencil). `NODES_POW` (default 4, slab
  up to 2^`NODES_POW` nodes) and `END_NODES` (pencil up to `END_NODES`^2 nodes) change that; `RESULT_DIR` sets the result
  directory (the runtime files do not name the parcelport, so use one directory per parcelport) and `REFERENCES=0`
  skips the FFTW MPI, P3DFFT++ and heFFT runs, which do not depend on the parcelport.
  `distributed_benchmark.sh` (2D) takes `NODES_POW`, `START_NODES_POW`, `RESULT_DIR` and `REFERENCES` in the same way.
  `START_NODES_POW=NODES_POW` runs a single node count (e.g. 16 nodes). With `HPXFFT_IN_ALLOCATION=1` the drivers run inside a
  buran `sbatch` job (`-N16 --ntasks-per-node=1 -c 48`) instead of from the login node.
- The FFTW and P3DFFT++ scripts pin the OpenMP threads (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`) inside the CPUs that
  Slurm gives each task.
- The HPX size runs pass `--hpx:ini=hpx.stacks.use_guard_pages=0`: every HPX thread stack with a guard page needs two
  memory mappings, and at 65536 x 65536 (65536 tasks) the process reaches `vm.max_map_count` ("mmap() failed to
  allocate thread stack") and hangs.
- Memory placement matters at large sizes: pages that one thread zero-fills end up in one NUMA domain, and a
  65536 x 65536 2D transform is then up to 10x slower (HPX-FFT loop: 32 s instead of 2.8 s on a node with 8 NUMA
  domains). The HPX-FFT working buffers are therefore allocated uninitialized and placed by the parallel transposes
  (the shared `loop` variants work in place and need none), the HPX-FFT examples fill their input in parallel, and the FFTW and P3DFFT++ examples do the same
  (`examples/common/first_touch.hpp`). Your own code should create the input with `vector_2d::uninitialized` /
  `vector_3d::uninitialized` and fill it in parallel. As a safety net the run scripts start every program with
  `numactl --interleave=all` (if `numactl` exists; disable with `NUMA_INTERLEAVE=0`).
- The shared variants (2D and 3D loop, sync, opt, naive and agas) do not transpose: after the r2c transforms of the
  rows they transform the other dimensions in place with FFTW's strided batched plans, which gather a few adjacent
  columns into a small buffer (`fftw_adapter::c2c_many`). The variants keep their own task structure and
  synchronization (parallel loop, global barriers, futures, AGAS actions). The 2D variants fall back to tiled
  transposes (blocks of 8 rows or columns per task) when one column exceeds the 512 KiB L2 cache (more than 32768
  rows): the strided plans take 5.2 s on 32 threads at 65536 x 65536 against 3.4 s for the transposes, but 0.40 s
  against 0.79 s at 32768 x 32768. The strategy can be forced with the optional `column_strategy` argument of
  `initialize`; the threshold was measured on buran only. The distributed variants still transpose, and the
  reported transpose/permute times of the strided paths are 0.
- The FFTW and P3DFFT++ examples create `runtimes/` and `plans/` in the working directory.
- Check that the nodes are healthy before timing: a node with stray processes that keep cores busy (`ps`, load average
  of an idle node) slows 48-thread runs by up to two orders of magnitude.

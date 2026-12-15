# HPX-FFT: Multidimensional Distributed FFTs leveraging Asynchronous Tasks and Communication Abstractions

HPX-FFT is an open-source library for FFT computation. Leveraging the asynchronous many-task runtime HPX, we aim to combine the performance of asynchronous parallelism in C++ and a powerful communication abstraction based on an Active Global Address Space with support for industry standard FFT backends such as FFTW3.

HPX-FFT computes 2D and 3D real-to-complex FFTs of even and odd sizes:
- Shared memory: a loop-based variant (`loop`) and task-based variants (`naive`, `sync`, `opt` and `agas` in 2D;
  `naive` and `sync` in 3D).
- Distributed memory: 2D with `loop` and `agas`, 3D with slab and pencil decomposition.

The one-dimensional FFTs use an FFTW backend; FFTW, P3DFFT++ and (optionally) heFFT serve as reference implementations.

## Dependencies

HPX-FFT depends on [HPX](https://hpx-docs.stellar-group.org/latest/html/index.html) for asynchronous task-based parallelization. Further one-dimensional FFTs are computed via an [FFTW](https://www.fftw.org/) backend.
HPX-FFT requires HPX 2.0.0 or newer (built with C++20) and a C++20 compiler.

As a reference implementation [P3DFFT++](https://p3dfft.readthedocs.io/en/latest/p3dfft++_documentation.html) is used.

### Install dependencies

All dependencies can be installed using [Spack](https://github.com/spack/spack) (1.x).
`spack-repo/setup_spack.sh` (run it from inside `spack-repo/`) clones Spack v1.1.1 into `$HOME/spack`, finds compilers
and externals, and adds the HPX recipe in `spack-repo/spack_repo/hpxfft` that is used by the CI.

- For HPX we recommend: `spack install hpxfft.hpx@2.0.0 cxxstd=20 networking=tcp max_cpu_count=256`
  (HPX 2.0 requires `cxxstd=20`, which the recipe selects by default for 2.x; 1.x defaults to `cxxstd=17`).
  `networking` takes any combination of `tcp`, `mpi` and `lci`, or `all` for all three, e.g. `networking=tcp,mpi`.
- For FFTW we recommend `spack install fftw@3.3.10 +mpi +openmp`
- For P3DFFT++ we recommend `spack install p3dfft3@develop +fftw +mpi`
- For the optional [heFFT](https://github.com/icl-utk-edu/heffte) reference we recommend
  `spack install heffte@2.4.1 +fftw` (the FFTW backend is required; add `heffte@2.4.1 +fftw` to the environment of the
  other packages so that it uses the same FFTW and Open MPI).

The MPI parcelport needs `MPI_THREAD_MULTIPLE`. On InfiniBand machines a default Open MPI build (no UCX, no verbs) sends
its traffic over IPoIB TCP, which is 3 to 5 times slower than the native InfiniBand path on buran. Use an Open MPI built
with UCX and a UCX with thread support: `spack install hpxfft.hpx@2.0.0 networking=mpi ^openmpi fabrics=ucx ^ucx +thread_multiple`.
The UCX modules of a cluster usually lack thread support (`ucx_info -b` shows `ENABLE_MT 0`), then UCX is not selected and
the MPI parcelport cannot run over InfiniBand. The `hpxfft_x86_buran` environment contains this configuration.

The distributed tests need the TCP parcelport (`tcp`, `all` or a combination with `tcp`), because the test launcher
starts the localities over TCP. With an MPI-only HPX every multi-locality test aborts with
"Could not find usable bootstrap parcelport".

The requirements can be also installed using the provided spack environments in `spack-repo/environments`, e.g.
`spack env create hpxfft_x86_buran spack-repo/environments/hpxfft_x86_buran.yaml` (the
environments add the HPX recipe in `spack-repo/spack_repo/hpxfft` themselves). `hpxfft_ci.yaml` is the CI
environment (HPX 2.0.0, TCP). The machine environments `hpxfft_x86_buran` and `hpxfft_x86_nasrin`
use HPX 2.0.0 (`cxxstd=20`) with GCC 14.2.0 and `networking=all`, so both can run the distributed tests. Only the buran,
nasrin and CI environments are maintained; `hpxfft_x86_epyc.yaml` and `hpxfft_arm_ookami.yaml` are the unchanged
v0.1.0 files (HPX 1.11) and are not used by the scripts.

### HPX with all six parcelports (LCW, OpenSHMEM and GASNet)

HPX master has the TCP, MPI, LCI and (optional) LCW parcelports; the OpenSHMEM (PR 7519) and GASNet (PR 7655) parcelports are
separate pull requests. A build of HPX with both merged into master and with LCW enabled (`HPX_WITH_PARCELPORT_LCW=ON`,
`HPX_WITH_FETCH_LCW=ON`; LCW uses its MPI backend here), with GASNet-EX (PAR mode, `-fPIC`, conduits ibv,
mpi, smp and udp), an Open MPI with OSHMEM over UCX 1.18.1 (`+thread_multiple`), FFTW, P3DFFT++ and heFFT is installed in
`/work/alex/git_workspace/hpx-all-parcelports` and linked from `~/hpx_parcelports/hpx-all-parcelports`. Source its
`env.sh` before the compile scripts; they then use this HPX instead of a spack environment:
```
source ~/hpx_parcelports/hpx-all-parcelports/env.sh
./compile.sh && ./compile_hpxfft_examples.sh && ./compile_fftw_examples.sh && ./compile_p3dfft_example.sh && ./compile_tests.sh
```
`env.sh` sets `HPX_DIR`, `PKG_CONFIG_PATH` (HPX's CMake config finds GASNet-EX and OpenSHMEM again through pkg-config),
`CMAKE_PREFIX_PATH`, `PATH` and `LD_LIBRARY_PATH`. Every run enables one parcelport as the bootstrap and switches the
others off (`ini` below is the same set of options as for the MPI parcelport):
```
ini() { for p in tcp mpi lci lcw openshmem gasnet; do [ $p = $1 ] && echo -n "--hpx:ini=hpx.parcel.$p.enable=1 --hpx:ini=hpx.parcel.$p.priority=1000 " || echo -n "--hpx:ini=hpx.parcel.$p.enable!=0 "; done; echo "--hpx:ini=hpx.parcel.bootstrap=$1 --hpx:ini=hpx.max_idle_loop_count=0"; }
srun --mpi=pmix -N2 -n2 ./app $(ini tcp)    # also mpi, lci and lcw
oshrun -n 2 --map-by ppr:1:node --bind-to none --mca osc ucx -x SMA_SYMMETRIC_SIZE=1G -x LD_LIBRARY_PATH ./app $(ini openshmem) --hpx:ignore-batch-env
GASNET_IBV_SPAWNER=mpi GASNET_PHYSMEM_MAX='167 GB' mpirun -n 2 --map-by ppr:1:node --bind-to none -x GASNET_IBV_SPAWNER -x GASNET_PHYSMEM_MAX -x LD_LIBRARY_PATH ./app $(ini gasnet) --hpx:ignore-batch-env
```
The OpenSHMEM parcelport of PR 7519 initializes OpenSHMEM in every process of a build that contains it, which hangs
plain TCP runs with more than one locality (also the HPX-FFT test launcher); this HPX starts it only when it is enabled
and bootstraps the job (`hpx.parcel.bootstrap=openshmem`, like the GASNet parcelport), and `hpxrun.py -p openshmem` sets
that. A distributed hello world over each of the six parcelports on two buran nodes passes with these commands
(`hpx-all-parcelports/smoke`; LCW was checked with the same `srun` line as MPI). Do not pass `--mca sshmem_base_start_address 0` (which `hpxrun.py -r oshrun` adds) to this
Open MPI: SHMEM initialization fails with it. `GASNET_PHYSMEM_MAX` avoids a 30 second probe of the pinnable memory at
start-up.

## How to Compile HPX-FFT

We provide simple compilation scripts. On known machines (buran and nasrin) they load GCC 14.2.0 and
activate the matching spack environment if it exists; elsewhere they use the compiler and packages of the current
environment. They can be easily tailored towards specific needs. `compile_tests.sh` and `compile_hpxfft_examples.sh`
use the installed library in `install/lib64` (buran, nasrin); elsewhere
`compile_tests.sh` uses the directory of the installed `HPXFFTConfig.cmake`.

- `compile.sh`: builds the library in `build/` and installs it to `install/`.
- `compile_hpxfft_examples.sh`: builds the HPX-FFT examples in `examples/hpxfft/build` against `install/`.
- `compile_fftw_examples.sh`: builds the FFTW reference examples in `examples/fftw/build`.
- `compile_p3dfft_example.sh`: builds the P3DFFT++ reference example in `examples/p3dfft/build` (needs P3DFFT++).
- `compile_heffte_examples.sh`: builds the heFFT reference examples in `examples/heffte/build` (needs heFFT with the FFTW
  backend, found through `CMAKE_PREFIX_PATH` (spack environment or `env.sh`); `HEFFTE_ROOT=<heFFT prefix>` points it to
  another install). Not part of the default build line above: run it when heFFT is installed.
  The benchmark drivers skip a reference that was not built.
- `compile_tests.sh`: builds the tests in `test/build`.

Submitted with `sbatch`, the scripts write their logs to the submit directory (`output_compile*_<jobid>.log` and
`output_error_compile*_<jobid>.log`).

## Problem Sizes

The size of the real input is `nx x ny x nz` (3D) or `nx x ny` (2D); even and odd sizes are supported. Every row of the last dimension holds `2 * (nz / 2 + 1)` doubles, of which the first `nz` are the real input. Pass `nz` (3D) or `ny` (2D) as last argument of `initialize`; without it the size is derived from the row length and assumed to be even.

Distributed runs split the input into equal blocks of rows in x (slab and 2D) or blocks in x and y (pencil, on a square number of localities). Every locality passes its block; the blocks must have the same shape on all localities, which is checked during initialization. The dimensions that are redistributed during the computation (y for slab and 2D, z for pencil) are split into blocks of `n / L` entries, where the first `n % L` blocks hold one more, so no divisibility is required. With `set_transposed_output(true)` the result stays in this distribution; `local_y_count()` and `local_y_offset()` (slab, 2D) or `local_z_count()` and `local_z_offset()` (pencil) give the block of the locality; for the pencil, whose transposed output has the layout `(y_local, z_local, x)`, `local_y_count()` and `local_y_offset()` give its y block (the block of its position in x, not the y block of its input). The sizes must provide at least one entry per locality in the redistributed dimension (`ny` for slab, `ny / 2 + 1` for 2D, `nz / 2 + 1` for pencil). The distributed 2D `agas` component is the exception: it derives `ny` from the row length (so `ny` must be even) and needs `ny / 2 + 1` divisible by the number of localities. The distributed examples split `nx` (and for the pencil `ny`) evenly and exit with a message if it is not divisible by the number of localities (by `P` for the pencil on `P x P` localities).

In the 2D `loop`, the 3D slab and the 3D pencil the split of a block for the communication runs inside the FFT tasks of the block, so its time is part of the `*_fftw` measurements and `first_split` and `second_split` (for the pencil also `third_split`) stay near zero. Only the last split of the pencil without transposed output (`fourth_split`) is a separate loop. The 3D slab also runs the first FFT, the permute and the second FFT of an x-slice in one task, so there `first_fftw` holds all three and `first_permute` and `second_fftw` are zero.

The exchange blocks are large, and freshly allocated memory has to be registered with the network layer for every exchange (about 1.2 ms per 67 MB block with touched pages, 6 ms without). `vector_2d` and `vector_3d` therefore keep freed buffers of at least 1 MiB in a pool and reuse them, which keeps the pages mapped and lets a registration cache hit (`HPXFFT_BUFFER_POOL=0` switches the pool off, `hpxfft::util::release_buffer_pool()` frees the kept memory). The loop examples run `--warmup` untimed transforms (default 1) before the timed one: the first exchange of a process sets up the network connections and fills the pool, so the timed transform reuses the memory. `--warmup=0` measures the cold first transform. With LCI built with `LCI_USE_REG_CACHE=ON` the registration cache is on by default (`LCI_ATTR_USE_REG_CACHE=0` switches it off). On 4 nodes (512^3 slab) the exchange dropped from 31 ms to 22 ms with the pool and to 19 ms with the pool and the cache; the cache alone, without the pool, is slower.

Every object computes one transform per `initialize`: the transform moves the data out of the object and returns it
as the result. To transform new data, call `initialize` again (with the new block) before the next transform. All
classes, shared and distributed, throw `std::logic_error` if a transform is called again without a new `initialize`
(for the shared `loop` classes this holds for `fft_*_r2c_par` and `fft_*_r2c_seq` alike: one of them per `initialize`).

## Tests

Build the library (`compile.sh`) and the tests (`compile_tests.sh`), then run `ctest` in `test/build`. The sources are
grouped in folders: `test/unit` (vector types, utilities, FFTW wisdom), `test/shared` (one Catch2 program per shared
class, 2D and 3D), `test/distributed` (one Catch2 program per distributed class on one locality, and
`test/distributed/localities` for the multi-locality tests) and `test/common` (the naive DFT reference and the checks
shared by the tests).
- `test_*`: Catch2 unit tests of the shared and distributed variants, the AGAS components, the vector types, the
  utilities and FFTW wisdom.
- `dist_*`: correctness tests that start 1 to 16 localities on the local machine (`run_localities.sh`, two
  threads each) and compare the result with a naive DFT reference. They cover slab (1-4 localities), pencil
  (1, 4, 9 and 16) and 2D (1-4) with all run flags, the shared variants on one locality (`dist_shared*`), the AGAS
  components (`dist_agas2d_*`), wisdom export and import on four localities (`dist_wisdom_L4`) and sizes that must
  be rejected on every locality (`dist_reject_*`).

Most distributed tests are named `dist_<mode>_L<n>_<nx>x<ny>x<nz>_<flag>_t<0|1>`: mode `slab`, `pencil` or `2d`
(`nz` is 0), `n` localities, the run flag, and whether the result stays transposed (`t1`). They use the default HPX
ports, so ctest serializes them with a resource lock; every locality is killed after 180 s (ctest timeout 200 s).
```
ctest                   # all tests
ctest -E '^dist_' -j 4  # unit tests only
ctest -R '^dist_'       # distributed tests only
ctest -R '^dist_pencil_L9'
```
The CI runs the two groups as separate steps.

## How to Run Examples

### HPX-FFT

The executables are built in `examples/hpxfft/build`:

| Executable | Dimension | Memory |
|---|---|---|
| `hpxfft_shared_loop_2d`, `hpxfft_shared_naive_2d`, `hpxfft_shared_sync_2d`, `hpxfft_shared_opt_2d`, `hpxfft_shared_agas_2d` | 2D | shared |
| `hpxfft_shared_loop_3d`, `hpxfft_shared_naive_3d`, `hpxfft_shared_sync_3d` | 3D | shared |
| `hpxfft_distributed_loop_2d`, `hpxfft_distributed_agas_2d` | 2D | distributed |
| `hpxfft_distributed_loop_3d_slab`, `hpxfft_distributed_loop_3d_pencil` | 3D | distributed |

All examples take `--nx`, `--ny` (and `--nz` in 3D), `--plan` (FFTW planning flag: estimate, measure, patient or
exhaustive), `--header` (write the header of the runtime file), `--result` (print the result) and `--wisdom_file`
(see below). The 2D shared examples choose how the columns are transformed with `--column_strategy=automatic`
(default), `strided` (in place) or `tiled` (transposes). The shared loop examples choose `--run=par` (default) or
`seq`. In the distributed examples `--run`
selects the communication:

| `--run` | Description | Examples |
|---|---|---|
| `scatter` (default) | HPX scatter collectives | all distributed |
| `all_to_all` | loop examples: direct exchange between the localities (routed below three localities); agas: HPX all-to-all collective | all distributed |
| `all_to_all_routed` | all-to-all routed through a root site (reference) | loop 2D, slab, pencil |
| `scatter_hierarchical` | scatter over hierarchical communicators, tuned with `--hier_arity` (default 2) and `--hier_threshold` (default 16) | loop 2D, slab, pencil |
| `scatter_async` | scatter without global synchronization; each part waits only for its own data | slab, pencil |

With `--transposed_out=1` the loop examples (2D, slab, pencil) skip the final transpose or exchange and keep the
result in the transposed distribution (see Problem Sizes).

Shared examples:
```
1=Base size of the problem
2=FFTW Planning flag (estimate/measure)
3=Print info into runtime file (true/false)
4=Number of HPX threads
./hpxfft_shared_loop_2d --nx=$1 --ny=$1 --plan=$2 --header=$3 --hpx:threads=$4
```
or
```
./hpxfft_shared_naive_3d --nx=$1 --ny=$1 --nz=$1 --plan=$2 --header=$3 --hpx:threads=$4
```

Distributed examples with slurm:
```
1=Base size of the problem
2=FFTW Planning flag (estimate/measure)
3=Print info into runtime file (true/false)
4=Communication (see --run above)
5=Number of HPX threads
6=Number of HPX localities
7=Partition

srun --mpi=pmix -p $7 -N 2 -n $6 -c $5 ./examples/hpxfft/build/hpxfft_distributed_loop_2d --nx=$1 --ny=$1 --plan=$2 --header=$3 --run=$4 --hpx:ini=hpx.parcel.mpi.enable=1 --hpx:ini=hpx.parcel.tcp.enable=0 --hpx:ini=hpx.parcel.lci.enable=0
```
or
```
srun --mpi=pmix -p $7 -N 2 -n $6 -c $5 ./examples/hpxfft/build/hpxfft_distributed_loop_3d_slab --nx=$1 --ny=$1 --nz=$1 --plan=$2 --header=$3 --run=$4 --hpx:ini=hpx.parcel.mpi.enable=1 --hpx:ini=hpx.parcel.tcp.enable=0 --hpx:ini=hpx.parcel.lci.enable=0
```
The pencil example needs a square number of localities. `scripts/` holds ready-made `sbatch` scripts for the 3D
examples on buran.

### FFTW wisdom

Planning with `measure`, `patient` or `exhaustive` can take long. FFTW wisdom stores what the planner learned, so a
later run with the same sizes and flags plans almost instantly and picks the same algorithms.
All HPX-FFT examples accept `--wisdom_file=<path>`: the file is imported (if it exists) before the first plan and
written after the run. Without the option nothing changes. Wisdom depends on the CPU, the FFTW version and the number
of threads, so keep the files machine-local: `*.wis` and `wisdom/` are git-ignored and no wisdom file is part of the
repository.
```
./hpxfft_shared_loop_3d --nx=256 --ny=256 --nz=256 --plan=patient --wisdom_file=wisdom/loop_3d.wis
```
In code, use `hpxfft/util/fftw_wisdom.hpp`:
- `bool hpxfft::util::import_wisdom(const std::string &path)` merges the file into the wisdom of this process and
  returns false if it is missing or invalid (it never throws for a missing file).
- `void hpxfft::util::export_wisdom(const std::string &path)` creates the parent directory, writes to a temporary
  file and renames it atomically; it throws `std::runtime_error` on failure.

Import before calling `initialize` and export while at least one HPX-FFT object is still alive: when the last live
HPX-FFT object of the process is destroyed, it calls `fftw_cleanup()`, which discards the wisdom (destroying one
object while others are alive keeps their plans and the wisdom). Both calls share a lock with the planning in HPX-FFT, as
the FFTW planner is not thread-safe. Wisdom is per process, so every locality imports for itself. Several
localities may export to the same file safely, but the last writer wins; use one file per locality (e.g. with the
locality id in the name) to keep all of them. The distributed examples export from locality 0 only. Wisdom is only
valid for the FFTW build and machine type it was created on.

The FFTW reference examples take the file as an optional last argument (after `header`): `./fftw_omp_2d 8 4096 4096
measure 0 wisdom/omp_2d.wis`. The MPI variants read it on rank 0 and broadcast it (`fftw_mpi_broadcast_wisdom`) before
planning and gather it (`fftw_mpi_gather_wisdom`) before rank 0 writes it. P3DFFT++ has no plan flag and no wisdom.

The benchmark scripts create and reuse wisdom automatically. With `measure`, `patient` or `exhaustive` they set
`FFTW_WISDOM_DIR` (default `wisdom/` in the directory the benchmark runs in, `WISDOM_DIR` overrides it, `WISDOM=0`
turns it off). When no `--wisdom_file` is given, the examples then use
`<FFTW_WISDOM_DIR>/<example>_<plan>_<sizes>_n<ranks>_t<threads>.wis`. The first run of a configuration plans and writes
the file, and the repeats load it, so all repeats use the same plans and only the first one pays for planning (the
reported planning time of the repeats is then almost zero). `estimate` never uses wisdom. For multi-node runs the
directory must be on a shared file system, because every locality reads the file itself. Keep the wisdom of different
machines or FFTW builds apart: it is only valid for the build and machine type it was created on.
`hpxfft::util::wisdom_file_name` builds the name in code.

### FFTW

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


## How to Run Benchmarks (wip)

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
  Open MPI has to start on the allocated nodes. `lcw` needs an HPX built with `HPX_WITH_PARCELPORT_LCW=ON`; `openshmem` and `gasnet` need the HPX with PR 7519 and 7655 and the
  examples built against it: source its `env.sh` (see above) before the benchmark script. `SMA_SYMMETRIC_SIZE` (default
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

## License

HPX-FFT is distributed under the Boost Software License, Version 1.0 (see [LICENSE](LICENSE)).

## The Team

The HPX-FFT library is developed by the [Scientific Computing](https://www.ipvs.uni-stuttgart.de/departments/sc/)
department at IPVS at the University of Stuttgart.
The project is a joined effort of multiple graduate, and PhD students under the supervision of
[Prof. Dr. Dirk Pflüger](https://www.f05.uni-stuttgart.de/en/faculty/contactpersons/Pflueger-00005/).
We specifically thank the follow contributors:

- [Alexander Strack](https://www.ipvs.uni-stuttgart.de/de/institut/team/Strack-00001/):
  Maintainer and [initial framework](https://doi.org/10.1007/978-3-031-32316-4_5).
- Heiko Häfner: Testing, CI and 3D support.

## How To Cite

```
@InProceedings{Strack2024_hpxfft,
  author={Strack, Alexander and Taylor, Christopher and Diehl, Patrick and Pfl{\"u}ger, Dirk},
  title={{Experiences Porting Distributed Applications to Asynchronous Tasks: A Multidimensional FFT Case-study}},
  booktitle={Asynchronous Many-Task Systems and Applications},
  year={2024},
  publisher={Springer Nature}
}
```
or
```
@techreport{haefner2026hpxfft,
  author      = {Heiko H{\"a}fner and Alexander Strack},
  title       = {{HPXFFT}: A Three-Dimensional {FFT} Framework Using Asynchronous Parallel Computation},
  institution = {Institute of Parallel and Distributed Systems, University of Stuttgart},
  type        = {Project Report},
  address     = {Stuttgart, Germany},
  year        = {2026}
}
```

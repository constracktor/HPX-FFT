# HPX-FFT: Multidimensional Distributed FFTs leveraging Asynchronous Tasks and Communication Abstractions

HPX-FFT is an open-source library for FFT computation. Leveraging the asynchronous many-task runtime HPX, we aim to combine the performance of asynchronous parallelism in C++ and a powerful communication abstraction based on an Active Global Address Space with support for industry standard FFT backends such as FFTW3.

HPX-FFT computes 2D and 3D real-to-complex FFTs of even and odd sizes:
- Shared memory: a loop-based variant (`loop`) and task-based variants (`naive`, `sync`, `opt` and `agas` in 2D;
  `naive` and `sync` in 3D).
- Distributed memory: 2D with `loop` and `agas`, 3D with slab and pencil decomposition.

The one-dimensional FFTs use an FFTW backend; FFTW and P3DFFT++ serve as reference implementations.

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

## How to Compile HPX-FFT

We provide simple compilation scripts. On known machines (buran and nasrin) they load GCC 14.2.0 and
activate the matching spack environment if it exists; elsewhere they use the compiler and packages of the current
environment. They can be easily tailored towards specific needs. `compile_tests.sh` and `compile_hpxfft_examples.sh`
use the installed library in `install/lib64` (buran, nasrin); elsewhere
`compile_tests.sh` uses the directory of the installed `HPXFFTConfig.cmake`.

- `compile.sh`: builds the library in `build/` and installs it to `install/`.
- `compile_hpxfft_examples.sh`: builds the HPX-FFT examples in `examples/hpxfft/build` against `install/`.
- `compile_fftw_examples.sh`: builds the FFTW and P3DFFT++ reference examples in `examples/fftw/build`.
- `compile_tests.sh`: builds the tests in `test/build`.

Submitted with `sbatch`, the scripts write their logs to the submit directory (`output_compile*_<jobid>.log` and
`output_error_compile*_<jobid>.log`).

## GPU support (cuFFT)

The real-to-complex FFTs also run on NVIDIA GPUs (`HPXFFT_WITH_CUDA=ON`): cuFFT does the 1D transforms as batched
plans (strided plans on the columns, no transpose on one GPU), CUDA kernels pack and transpose the data, and the GPUs of
the localities (one GPU per locality) exchange `hpx::thrust::device_vector` rows over HPX parcels. The classes keep the
data layouts and the uneven blocks of the CPU classes:

- `hpxfft::fft2D::shared::loop_gpu` and `hpxfft::fft3D::shared::loop_gpu`: one GPU, host in/out, and the device
  resident `upload()` / `fft_2d_r2c_device()` / `download()` (3D: `fft_3d_r2c_device()`), asynchronous on the stream of
  the object.
- `hpxfft::fft2D::distributed::loop_gpu`, `hpxfft::fft3D::distributed::slab_gpu` and
  `hpxfft::fft3D::distributed::pencil_gpu`: one GPU per locality; `initialize` takes `"mailbox"`, `"p2p"` or `"all_to_all"` as
  COMM_FLAG (a barrier after the upload, `set_synchronize_after_upload`, is a benchmarking aid), and the transposed output (`set_transposed_output`) skips the exchanges back.

Host copies: the `vector_2d` / `vector_3d` buffers are ordinary (pageable) memory, from which a copy blocks the calling
worker thread and runs at about half the PCIe bandwidth. The distributed classes and the 3D shared loop page-lock them
(`cudaHostRegister`) for the copies of a transform and unlock them before it returns (also on an exception; if the
registration fails the copies stay pageable), and the distributed classes write a non-transposed result into the input
buffer, whose pages are mapped already (`spike/pinned_copy.cu` compares pageable, registered and staged copies). The asynchronous `upload()` / `download()` of the 2D shared loop keep pageable copies.

Device-resident API of the distributed classes (2D `loop_gpu`, 3D `slab_gpu` and `pencil_gpu`): the shape-only
`initialize(nx, ny, COMM_FLAG, PLAN_FLAG, device)` (3D: `initialize(nx, ny, nz, COMM_FLAG, PLAN_FLAG, device)`) sets up
the shape, plans, one scratch buffer and the exchange(s), without a buffer for the data; then
`fft_2d_r2c_device(data, capacity_doubles, stream)` (3D: `fft_3d_r2c_device`) transforms a device buffer of the caller
in place, as often as needed. `layout()` (`hpxfft::util::local_layout`) describes the block of the locality for the
current `set_transposed_output`: the input is `in_rows = in_n0 x in_n1` padded rows of `in_row_len = 2 * (n / 2 + 1)`
doubles for the last dimension n (global indices of the first row `in_offset`, `in_offset1`; `in_n1 = 1` in 2D), the
output `out_n0 x out_n1 x out_n2` complex values from the start of the same buffer (global indices of the first one
`out_offset`, `out_offset1`, `out_offset2`; `out_n2 = 1` in 2D). Non-transposed, the output has the shape of the input
(2D: the x rows of the locality; slab: (x_local, y, z); pencil: (x_local, y_local, z)). Transposed: 2D (y_local, x),
the `local_y_count()` y frequencies times `nx` (the Y-slab layout of cuFFTMp); slab (y_local, z, x) with `y_local =
local_y_count()` from `local_y_offset()` (y distributed like the Y-slabs of cuFFTMp's shuffled 3D output, within a slab
the order of z and x differs); pencil (y_local, z_local, x) from (`local_y_offset()`, `local_z_offset()`). The buffer must
hold `buffer_doubles` doubles, the larger of the input and the output block (pencil: of the input and the x pencils,
the transposed block, which pass through the buffer for either output): with uneven splits the transposed block is
larger than the input on the first localities. It must be plain device memory (`cudaMalloc` / `cudaMallocAsync`) on the
GPU of the object, 16 byte aligned; host, managed or other-device memory and a too small capacity give
`std::invalid_argument` before any communication. Rejections: a call before `initialize` and a call (or an `initialize`)
while another transform of the object runs give `std::logic_error` on that locality only (nothing is sent, the object and the running
transform stay as they are; under correct use they occur alike on every locality). The checks of the buffer and the
stream, and the refusal of an object whose previous transform failed, are per locality and may differ between
localities: with `mailbox` such a rejection fails the transform (the peers get a failure marker, their transform
throws instead of waiting, see Failures below; every object needs a new `initialize`); with `p2p` and `all_to_all`
nothing is sent and the object stays usable, but peers that passed their checks wait in their exchange, so pass the
same kind of buffer on every locality. Stream contract: the transform is ordered
after the work queued on `stream` before the call (`nullptr`: the internal stream of the object, not the legacy default
stream), and work queued on `stream` after the call runs after it. `cudaStreamPerThread` is rejected
(`std::invalid_argument`): the call suspends and may resume on another OS thread, whose per-thread stream is another one. The call is collective, runs on an HPX thread,
suspends in the exchanges and returns once all its work is queued; its future is ready when the stream has passed the
end of the transform. The caller keeps the buffer alive and leaves it alone until then. Transports that stage device rows
through the host make HPX copy them with `thrust::copy` on the legacy default stream: work the caller keeps queued
there delays the exchange. One transform at a time per
object (`std::logic_error` otherwise); a failed transform leaves the buffer undefined and the object unusable until the
next `initialize`. The device calls do not update `get_measurement`. The host API (`initialize` with a `vector_2d` /
`vector_3d`, `fft_2d_r2c` / `fft_3d_r2c`, one transform per `initialize`, `set_transposed_output` before `initialize` in
3D) is the same transform on an internal buffer with the host copies around it, so both give the same bits. The 3D
shared loop has the host API only. Examples: `hpxfft_distributed_loop_gpu_2d_device`,
`hpxfft_distributed_loop_gpu_3d_slab_device` and `hpxfft_distributed_loop_gpu_3d_pencil_device`.

HPX has no GPU specific collectives. What it has since HPX master (2.1) is the serialization of
`hpx::thrust::device_vector` (parcels carry device memory: directly with a CUDA-aware MPI parcelport or a device
conduit, otherwise staged through pinned host memory by HPX itself). The distributed class builds on that:

- `mailbox` (recommended, default of the examples): every locality sends one block to each other locality with a plain action that deposits the
  block (a `device_vector` argument) in a mailbox of the destination, and unpacks each block as soon as it arrives, on a stream of its own, so unpacking
  overlaps the transfers of the other blocks. It works for any number of localities. Unlike `p2p` it does not copy the received row.
- `p2p`: the same with a channel communicator (`hpx::collectives::set` / `get` of a `device_vector`); `get` copies the received row. Works with the plain
  collectives API, no action registration.
- `all_to_all`: `hpx::collectives::all_to_all` with device rows and a pairwise threshold of 0, for comparison (slowest of the three). HPX routes an all_to_all of
  fewer than three sites through a root, so it is only accepted for three or more localities.

Failures: if the transform throws on one locality (a CUDA or allocation error, also before its rows are sent or after
its exchanges finished), the `mailbox` exchange sends a failure marker to the peers of that locality (once per
`initialize`: a marker does not invalidate rows already sent, a peer that completed the transform fails its next one); their receives then throw a
`std::runtime_error` naming the failed locality and its error, they fail in turn and tell their own peers (the other
group of the pencil), so every locality ends the transform with an error. `p2p` and `all_to_all` have no such side
channel: the peers of a locality that failed before sending wait forever in their `get` / `all_to_all`, as does every
locality in the barrier of `set_synchronize_after_upload` if one fails before it (stop the job, e.g. with a time limit).
Rows nobody received (after a failure) are dropped when the object is destroyed or initialized again, and at the
latest when the HPX runtime shuts down.

Requirements: CUDA 12.4 or newer (12.8 tested; nvcc 13 aborts on HPX archives), and an HPX built with
`HPX_WITH_CUDA=ON` and `HPX_WITH_THRUST=ON` from a master that has the thrust serialization, e.g. the master of
2026-12-02 (`e162ab710c03e5d32c34a08bb0a058196ac1cba9`; later masters with the nvcc problem of
`task_size_chunk_size.hpp` need a patched header). For direct device-to-device transfers add
`HPX_WITH_PARCELPORT_CUDA_SUPPORT=ON` (CUDA-aware Open MPI/MPICH) or a device conduit
(`HPX_WITH_DEVICE_CONDUIT_UCX=ON` / `HPX_WITH_DEVICE_CONDUIT_NCCL=ON`). The spack environment
`spack-repo/environments/hpxfft_gpu_a100.yaml` and the variants `thrust`, `cuda_parcelport` and `device_conduit` of the
hpx package describe that setup.

- `compile_gpu.sh`: builds the library with the cuFFT backend in `build_gpu/` and installs it to `install_gpu/`; the
  environment variables `HPX_DIR`, `CUDA_HOME`, `CUDA_ARCHITECTURES` and `CUDA_HOST_COMPILER` select HPX and CUDA.
- Examples (built when the installed library has the backend): `hpxfft_shared_loop_gpu_{2d,3d}`,
  `hpxfft_distributed_loop_gpu_2d`, `hpxfft_distributed_loop_gpu_3d_slab` and `hpxfft_distributed_loop_gpu_3d_pencil`
  (`--run=mailbox|p2p|all_to_all --device=<n> --repeat=<n>`), their device-resident variants `*_device`, and
  the plain cuFFT reference `examples/cufft/cufft_2d.cu`. Start one locality per GPU, e.g.
  `srun --mpi=pmix -n 4 --gpus-per-task=1 --gpu-bind=single:1 hpxfft_distributed_loop_gpu_2d --nx=16384 --ny=16384`.
  Transports: `--hpx:ini=hpx.parcel.mpi.device_memory=1|0`, `--hpx:ini=hpx.parcel.device_conduit=ucx|nccl`. The NCCL conduit creates its
  communicators on first use, which dominates a single transform; use `--repeat` to measure the steady state.
- Tests: `ctest -L gpu` (they skip themselves without a CUDA device); the multi-locality ones are
  `gpu_dist_*` (run on 1 to 4 localities, sharing the GPUs of the node if it has fewer), those of the device-resident
  API `gpu_dev_*`.
- Benchmarks: `benchmark/gpu_benchmark.sh shared` and `gpu_benchmark.sh strong|weak mailbox|p2p|all_to_all
  mpi_device|mpi_staged|tcp|ucx|nccl [--device_resident]` (environment `PARTITION`, `GPUS_PER_NODE`, `BASE_POW`,
  `GPU_POW`, `DIM=2d|slab|pencil`, `REPEAT`; `--device_resident` runs the device-resident example of `DIM` with
  `--repeat=$REPEAT`, default 10).
- cuFFTMp (2D and 3D r2c) as the distributed GPU reference: `examples/cufft/cufftmp_2d.cu` (a 3D transform with the
  sixth argument nz; `spike/run_scaling_cufftmp.sh` runs the 2D scaling).
- `spike/dv_exchange.cu` measures the exchange of `device_vector` rows between localities (bandwidth, content, device of
  the received memory) for the per-peer channel and for `all_to_all`.

Limitations: double precision only; the scatter and agas variants have no GPU version; `all_to_all` needs at least three
localities (per direction for the pencil), below that HPX routes it through a root; `srun --mpi=pmix` fails on anvil
with the Open MPI of the spack view (PMIx munge plugin missing; it works on the toranj nodes with Open MPI 5.0.8; 5.0.5 fails over two nodes): start the localities as plain processes (TCP
parcelport, `CUDA_VISIBLE_DEVICES` per locality) as `test/gpu/run_gpu_localities.sh` does, or set `LAUNCHER=local` for
the benchmark scripts. Every locality must see exactly one GPU (`--gpu-bind=single:1` or `CUDA_VISIBLE_DEVICES`): HPX
allocates received device rows on the GPU that is current on its threads, and the classes copy a row that landed on
another GPU over peer to peer, but a locality with several visible GPUs crashed in HPX's deserialization in the spike.

## Problem Sizes

The size of the real input is `nx x ny x nz` (3D) or `nx x ny` (2D); even and odd sizes are supported. Every row of the last dimension holds `2 * (nz / 2 + 1)` doubles, of which the first `nz` are the real input. Pass `nz` (3D) or `ny` (2D) as last argument of `initialize`; without it the size is derived from the row length and assumed to be even.

Distributed runs split the input into equal blocks of rows in x (slab and 2D) or blocks in x and y (pencil, on a square number of localities). Every locality passes its block; the blocks must have the same shape on all localities, which is checked during initialization. The dimensions that are redistributed during the computation (y for slab and 2D, z for pencil) are split into blocks of `n / L` entries, where the first `n % L` blocks hold one more, so no divisibility is required. With `set_transposed_output(true)` the result stays in this distribution; `local_y_count()` and `local_y_offset()` (slab, 2D) or `local_z_count()` and `local_z_offset()` (pencil) give the block of the locality; for the pencil, whose transposed output has the layout `(y_local, z_local, x)`, `local_y_count()` and `local_y_offset()` give its y block (the block of its position in x, not the y block of its input). The sizes must provide at least one entry per locality in the redistributed dimension (`ny` for slab, `ny / 2 + 1` for 2D, `nz / 2 + 1` for pencil). The distributed 2D `agas` component is the exception: it derives `ny` from the row length (so `ny` must be even) and needs `ny / 2 + 1` divisible by the number of localities. The distributed examples split `nx` (and for the pencil `ny`) evenly and exit with a message if it is not divisible by the number of localities (by `P` for the pencil on `P x P` localities).

In the 2D `loop`, the 3D slab and the 3D pencil the split of a block for the communication runs inside the FFT tasks of the block, so its time is part of the `*_fftw` measurements and `first_split` and `second_split` (for the pencil also `third_split`) stay near zero. Only the last split of the pencil without transposed output (`fourth_split`) is a separate loop.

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

The reference executables in `examples/fftw/build` are `fftw_omp_*`, `fftw_threads_*` (shared) and
`fftw_mpi_omp_*`, `fftw_mpi_threads_*` (distributed), each for `2d` and `3d`, plus `p3dfft_mpi_omp` (P3DFFT++, 3D).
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


## How to Run Benchmarks (wip)

Compile the examples first and run the scripts from the repository root, e.g.
`./benchmark/shared_3D_benchmark.sh measure`. They pick the cluster by hostname (rostam1 with the buran partition, or
`BENCH_TARGET=nasrin` for the 128 core node nasrin0) and exit elsewhere. The shared scripts submit `sbatch` jobs that are not pinned to a node, the
distributed and message scripts call `srun` for every run. The jobs use the scripts in `benchmark/sbatch_scripts/`
and write the runtimes to `<shared|distributed|message>_benchmark_on_<partition>/`.

- `shared_3D_benchmark.sh estimate/measure`: strong, weak and problem size scaling of the 3D shared examples (and
  the slab example on one locality) against `fftw_{omp,threads,mpi_omp,mpi_threads}_3d`.
- `distributed_3D_benchmark.sh estimate/measure <run> tcp/mpi/lci`: strong scaling of slab (1 to 16 nodes) and pencil
  (1, 4, 9, 16 nodes) against FFTW MPI and P3DFFT++, weak scaling of slab against FFTW MPI; `<run>` is passed as
  `--run`.
- `message_3D_benchmark.sh <run> tcp/mpi/lci`: message size scaling of the slab example on two nodes.
- `shared_benchmark.sh`, `distributed_benchmark.sh`, `message_benchmark.sh`: the 2D counterparts (same arguments)
  with the `*_2d` examples. The 2D agas component needs an even `ny` with `ny / 2 + 1` divisible by the number of
  localities, so the run scripts use `ny = size - 2` (and `nx = size`) for `hpxfft_distributed_agas_2d`.

Notes on the run scripts:

- The FFTW and P3DFFT++ scripts pin the OpenMP threads (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`) inside the CPUs that
  Slurm gives each task.
- The HPX size runs pass `--hpx:ini=hpx.stacks.use_guard_pages=0`: every HPX thread stack with a guard page needs two
  memory mappings, and at 65536 x 65536 (65536 tasks) the process reaches `vm.max_map_count` ("mmap() failed to
  allocate thread stack") and hangs.
- Memory placement matters at large sizes: pages that one thread zero-fills end up in one NUMA domain, and a
  65536 x 65536 2D transform is then up to 10x slower (HPX-FFT loop: 32 s instead of 2.8 s on a node with 8 NUMA
  domains). The HPX-FFT working buffers are therefore allocated uninitialized and placed by the parallel transposes
  (the shared `loop` variants work in place and need none), the HPX-FFT examples fill their input in parallel, and the FFTW and P3DFFT++ examples do the same
  (`examples/fftw/first_touch.hpp`). Your own code should create the input with `vector_2d::uninitialized` /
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

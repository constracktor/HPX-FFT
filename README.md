# HPX-FFT: Multidimensional Distributed FFTs leveraging Asynchronous Tasks and Communication Abstractions

HPX-FFT is an open-source library for FFT computation. Leveraging the asynchronous many-task runtime HPX, we aim to combine the performance of asynchronous parallelism in C++ and a powerful communication abstraction based on an Active Global Address Space with support for industry standard FFT backends such as FFTW3.

HPX-FFT computes 2D and 3D real-to-complex FFTs of even and odd sizes:
- Shared memory: a loop-based variant (`loop`) and task-based variants (`naive`, `sync`, `opt` and `agas` in 2D;
  `naive` and `sync` in 3D).
- Distributed memory: 2D with `loop` and `agas`, 3D with slab and pencil decomposition.

FFTW, P3DFFT++ and heFFT serve as reference implementations.

## Dependencies

HPX-FFT needs [HPX](https://hpx-docs.stellar-group.org/latest/html/index.html) 2.0.0 or newer and a C++20 compiler.
The one-dimensional FFTs use [FFTW](https://www.fftw.org/). The references are optional:
[P3DFFT++](https://p3dfft.readthedocs.io/en/latest/p3dfft++_documentation.html) and
[heFFT](https://github.com/icl-utk-edu/heffte).

All dependencies can be installed with [Spack](https://github.com/spack/spack) (1.x; `spack-repo/setup_spack.sh` sets it up):
```
spack install hpxfft.hpx@2.0.0 cxxstd=20 networking=tcp max_cpu_count=256   # networking: any of tcp, mpi, lci, or all
spack install fftw@3.3.10 +mpi +openmp
spack install p3dfft3@develop +fftw +mpi
spack install heffte@2.4.1 +fftw
```
The environments in `spack-repo/environments` install the requirements at once, e.g.
`spack env create hpxfft_x86_buran spack-repo/environments/hpxfft_x86_buran.yaml`.

The distributed tests need the `tcp` parcelport. For the MPI parcelport and HPX builds with LCW, OpenSHMEM and GASNet see
[docs/parcelports.md](docs/parcelports.md).

## How to Compile

The scripts load GCC 14.2.0 and activate the spack environment on buran and nasrin; elsewhere they use the current
environment. Run them from the repository root:

| Script | Builds |
|---|---|
| `compile.sh` | the library (`build/`, installed to `install/`) |
| `compile_hpxfft_examples.sh` | the HPX-FFT examples, `examples/hpxfft/build` |
| `compile_fftw_examples.sh` | the FFTW examples, `examples/fftw/build` |
| `compile_p3dfft_example.sh` | the P3DFFT++ example, `examples/p3dfft/build` |
| `compile_heffte_examples.sh` | the heFFT examples, `examples/heffte/build` |
| `compile_tests.sh` | the tests, `test/build` |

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
(see [docs/wisdom.md](docs/wisdom.md)). The 2D shared examples choose how the columns are transformed with `--column_strategy=automatic`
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
result in the transposed distribution (see [docs/problem-sizes.md](docs/problem-sizes.md)).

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

### Reference implementations

```
//              nodes ranks    prog              threads N_X N_Y N_Z  plan      header [ndim same_layout algorithm]
srun --mpi=pmix -N 2  -n 4  fftw_mpi_omp_3d         4     8   14  32  estimate    0
srun --mpi=pmix -N 2  -n 96 heffte_mpi_3d           1   512  512 512  estimate    1   2 0 p2p_plined
//              nodes ranks    prog              threads N_X N_Y N_Z  ndim      header
srun --mpi=pmix -N 2  -n 4  p3dfft_mpi_omp          4   512  512 512   2          1
```
All arguments and the 2D variants are described in [docs/reference-examples.md](docs/reference-examples.md).

## Tests

Build the library and the tests (`compile.sh`, `compile_tests.sh`), then run `ctest` in `test/build`
(`ctest -E '^dist_'` runs only the unit tests). See [docs/tests.md](docs/tests.md).

## Benchmarks

The scripts in `benchmark/` run the strong, weak and size scaling studies against the references, e.g.
`./benchmark/distributed_3D_benchmark.sh measure scatter lci`. See [docs/benchmarks.md](docs/benchmarks.md).

## More documentation

- [docs/problem-sizes.md](docs/problem-sizes.md): input layout, divisibility, transposed output, buffer pool
- [docs/wisdom.md](docs/wisdom.md): FFTW wisdom
- [docs/reference-examples.md](docs/reference-examples.md): FFTW, P3DFFT++ and heFFT examples
- [docs/parcelports.md](docs/parcelports.md): MPI parcelport, HPX with all six parcelports
- [docs/tests.md](docs/tests.md), [docs/benchmarks.md](docs/benchmarks.md)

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

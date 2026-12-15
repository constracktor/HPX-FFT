# Parcelports

Notes on the MPI parcelport and on HPX builds with all parcelports.

## MPI parcelport and the tests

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

## HPX with all six parcelports (LCW, OpenSHMEM and GASNet)

HPX master has the TCP, MPI, LCI, GASNet ([PR 7655](https://github.com/TheHPXProject/hpx/pull/7655), merged) and (optional)
LCW parcelports. The OpenSHMEM parcelport is still an open pull request
([PR 7519](https://github.com/TheHPXProject/hpx/pull/7519)). A build of HPX with it merged into master and with LCW enabled (`HPX_WITH_PARCELPORT_LCW=ON`,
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
The OpenSHMEM parcelport of [PR 7519](https://github.com/TheHPXProject/hpx/pull/7519) initializes OpenSHMEM in every process of a build that contains it, which hangs
plain TCP runs with more than one locality (also the HPX-FFT test launcher); this HPX starts it only when it is enabled
and bootstraps the job (`hpx.parcel.bootstrap=openshmem`, like the GASNet parcelport), and `hpxrun.py -p openshmem` sets
that. A distributed hello world over each of the six parcelports on two buran nodes passes with these commands
(`hpx-all-parcelports/smoke`; LCW was checked with the same `srun` line as MPI). Do not pass `--mca sshmem_base_start_address 0` (which `hpxrun.py -r oshrun` adds) to this
Open MPI: SHMEM initialization fails with it. `GASNET_PHYSMEM_MAX` avoids a 30 second probe of the pinnable memory at
start-up.

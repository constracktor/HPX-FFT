# FFTW wisdom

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

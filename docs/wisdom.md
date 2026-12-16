# FFTW wisdom

Planning with `measure`, `patient` or `exhaustive` can take long. FFTW wisdom stores what the planner learned, so a
later run with the same sizes and flags plans almost instantly and picks the same algorithms.
All HPX-FFT examples accept `--wisdom_file=<path>`: the file is imported (if it exists) before the first plan and
written after the run. Wisdom depends on the CPU, the FFTW version and the number of threads, so keep the files
machine-local (`*.wis` and `wisdom/` are git-ignored).
```
./hpxfft_shared_loop_3d --nx=256 --ny=256 --nz=256 --plan=patient --wisdom_file=wisdom/loop_3d.wis
```
In code, use `hpxfft/util/fftw_wisdom.hpp`:
- `bool hpxfft::util::import_wisdom(const std::string &path)` merges the file into the wisdom of this process and
  returns false if it is missing or invalid.
- `void hpxfft::util::export_wisdom(const std::string &path)` writes the file atomically and throws
  `std::runtime_error` on failure.

Import before `initialize` and export while at least one HPX-FFT object is alive: destroying the last object calls
`fftw_cleanup()`, which discards the wisdom. Wisdom is per process, so every locality imports for itself; the
distributed examples export from locality 0 only.

The FFTW reference examples take the file as an optional last argument after `header`. The benchmark scripts set
`FFTW_WISDOM_DIR` (default `wisdom/`, `WISDOM_DIR` overrides it, `WISDOM=0` turns it off) for `measure`, `patient` and
`exhaustive`: the first run of a configuration plans and writes the file and the repeats load it. For multi-node runs the
directory must be on a shared file system.

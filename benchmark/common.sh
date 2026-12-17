# Sourced by the benchmark drivers and the run scripts in sbatch_scripts/.
#
# DRY_RUN=1   print the launch lines but start nothing (srun, sbatch, oshrun, mpirun and launch_in_allocation.sh are skipped)
# SMOKE=1     small preset for a quick check of all scripts: 1 run per configuration and small sizes (bench_value)
# STUDIES     comma separated list of the studies a driver runs (strong, weak, size, message), default: all
# REFERENCES  auto (default): run the references (FFTW, P3DFFT++, heFFT) of a study unless an earlier complete run of this
#             driver marked them done in $REFERENCE_DIR (they do not depend on the parcelport, so one run is enough),
#             1: always run them, 0: never. SMOKE and DRY_RUN runs set no marker.

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    srun() { echo "DRY srun $*"; }
    sbatch() { echo "DRY sbatch $*"; }
    # openshmem and gasnet inside an allocation (HPXFFT_IN_ALLOCATION=1) start the example with oshrun or mpirun directly
    oshrun() { echo "DRY oshrun $*"; }
    mpirun() { echo "DRY mpirun $*"; }
fi

# bench_value NAME DEFAULT SMOKE_VALUE: the value of the environment variable NAME if it is set, SMOKE_VALUE with
# SMOKE=1, DEFAULT otherwise
bench_value() {
    local name=$1 default=$2 smoke=$3
    if [[ -n "${!name:-}" ]]; then echo "${!name}"
    elif [[ "${SMOKE:-0}" == "1" ]]; then echo "$smoke"
    else echo "$default"; fi
}

# want_study NAME: true if the study is in STUDIES
want_study() { [[ ",${STUDIES:-strong,weak,size,message}," == *",$1,"* ]]; }

# references_wanted DIR STUDY TAG: true if the references of the study are to be run (see REFERENCES). With auto they are
# skipped once references_done wrote the marker of this driver (TAG, e.g. 3d or 2d) for the study.
references_wanted() {
    case "${REFERENCES:-auto}" in
        1) return 0 ;;
        0) return 1 ;;
    esac
    if [[ -e "$1/$2_scaling/.references_done_$3" ]]; then
        echo "References: $2 ($3) done earlier in $1, skipped (REFERENCES=1 runs them again)"
        return 1
    fi
    return 0
}

# references_done DIR STUDY TAG: marks the references of the study as done (not for SMOKE and DRY_RUN, whose results are no
# reference), so a run that was killed half way is not skipped the next time
references_done() {
    if [[ "${SMOKE:-0}" != "1" && "${DRY_RUN:-0}" != "1" ]]; then touch "$1/$2_scaling/.references_done_$3"; fi
}

# numa_setup DEFAULT: sets NUMA to "numactl --interleave=all" if NUMA_INTERLEAVE (default DEFAULT) is 1. Pages that one
# thread touches first would all sit in one NUMA domain (up to 10x slower at large sizes); the pencil runs and
# P3DFFT++ first-touch their memory and do not need it.
numa_setup() {
    NUMA=""
    if [[ "${NUMA_INTERLEAVE:-$1}" == "1" ]] && command -v numactl >/dev/null 2>&1; then
        NUMA="numactl --interleave=all"
    fi
}

# wisdom_setup PLAN: with measure, patient or exhaustive the first run of a configuration saves its FFTW wisdom in
# $WISDOM_DIR (default $PWD/wisdom, shared file system for multi-node runs) and the repeats load it. WISDOM=0 disables it.
wisdom_setup() {
    if [[ "${WISDOM:-1}" == "1" && "$1" != "estimate" ]]; then
        export FFTW_WISDOM_DIR="$(realpath -m "${WISDOM_DIR:-$PWD/wisdom}")"
    fi
}

# omp_pin: pin the OpenMP threads to cores (inside the CPUs Slurm gives each task)
omp_pin() {
    export OMP_PROC_BIND=close
    export OMP_PLACES=cores
}

# header_for FILE: 1 if the example has to write the header into the runtime file, else 0. For the runtime files that
# several runs share (P3DFFT++ and heFFT slab and pencil). Within one driver run (BENCH_RUN_ID) the first call decides and
# leaves a marker next to the file: a compute node creates the file and the login node would still see the cached "no such
# file" on NFS. Standalone, the file content decides.
header_for() {
    local marker
    marker="$(dirname "$1")/.header_$(basename "$1")"
    if [[ -n "${BENCH_RUN_ID:-}" && "$(cat "$marker" 2>/dev/null)" == "$BENCH_RUN_ID" ]]; then echo 0; return; fi
    if [[ -n "$(head -c 1 "$1" 2>/dev/null)" ]]; then echo 0; return; fi
    if [[ -n "${BENCH_RUN_ID:-}" ]]; then echo "$BENCH_RUN_ID" > "$marker" 2>/dev/null; fi
    echo 1
}

# require_exe PATH: stop with an error if the executable is missing (srun would only print "No such file" per task)
require_exe() {
    if [[ ! -x "$1" ]]; then echo "Error: executable $1 not found (build it with the compile scripts)." >&2; exit 1; fi
}

# enter_dir BASE STUDY: create BASE/<STUDY>_scaling/{runtimes,plans} and change into it (the examples write the runtime
# and plan files relative to the current directory)
enter_dir() {
    mkdir -p "$1/$2_scaling/runtimes" "$1/$2_scaling/plans"
    cd "$1/$2_scaling" || exit 1
}

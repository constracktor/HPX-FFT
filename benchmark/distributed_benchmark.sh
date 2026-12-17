#!/usr/bin/bash
# Benchmark script for distributed memory, 2D
# Runs one benchmark after the other in the foreground (each step is an srun from this shell, not an sbatch job):
# start it in tmux/screen or with nohup, it takes hours.
# $1: FFTW planning flag (estimate/measure)
# $2: Collective (scatter/all_to_all)
# $3: HPX Parcelport (tcp/mpi/lci/lcw/openshmem/gasnet)
#
# Studies (STUDIES, default strong,weak,size):
#   strong  fixed size, 2^START_NODES_POW to 2^NODES_POW nodes
#   weak    the work per node stays constant (nx grows with the nodes, ny stays WEAK_SIZE)
#   size    fixed number of nodes (SIZE_NODES), sizes 2^SIZE_POW_START to 2^SIZE_POW_STOP
# Other variables: SMOKE=1 (small sizes, 1 run), DRY_RUN=1 (print the launch lines only), LOOP, REFERENCES=1/0 (force/skip the FFTW
# MPI and heFFT runs, which do not depend on the parcelport), RESULT_DIR and REFERENCE_DIR (see below).
################################################################################
# Config
################################################################################
TOP_DIR=$(pwd)
EXAMPLES_DIR=$TOP_DIR/examples
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
export BENCH_RUN_ID=${BENCH_RUN_ID:-$(date +%s%N)}  # see header_for in common.sh

# HPX-FFT implementations
HPXFFT_EXECUTABLES=(
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_distributed_loop_2d"
    # the 2D agas component needs ny / 2 + 1 divisible by the number of localities: the run scripts use ny = size - 2
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_distributed_agas_2d"
)
# FFTW implementations
FFTW_EXECUTABLES=(
    "$EXAMPLES_DIR/fftw/build/fftw_mpi_omp_2d"
    "$EXAMPLES_DIR/fftw/build/fftw_mpi_threads_2d"
)
# heFFT reference (built when heFFT is found): one MPI rank per core, heFFT is not threaded
HEFFTE_EXECUTABLES=(
    "$EXAMPLES_DIR/heffte/build/heffte_mpi_2d"
)
HEFFTE_RANKS_PER_NODE=${HEFFTE_RANKS_PER_NODE:-48}

# Get current hostname
HOSTNAME=$(hostname -s)
# HPXFFT_IN_ALLOCATION=1: started with sbatch inside a buran allocation (e.g. 16 nodes), see parcelport.sh
if [[ "$HOSTNAME" == "rostam1" || ( "${HPXFFT_IN_ALLOCATION:-0}" == "1" && "${SLURM_JOB_PARTITION:-}" == "buran" ) ]]; then
    PARTITION=buran
    START_NODES_POW=${START_NODES_POW:-0}
    NODES_POW=${NODES_POW:-4}
    THREADS=48
    module load gcc/14.2.0
else
    echo "Hostname is $HOSTNAME — no action taken."
    exit 1
fi

USAGE="Usage: distributed_benchmark.sh estimate/measure scatter/all_to_all tcp/mpi/lci/lcw/openshmem/gasnet"
FFTW_PLAN=$1
COLLECTIVE=$2
PARCELPORT=$3
if [ -z "$FFTW_PLAN" ]; then echo "Error: FFTW_PLAN parameter not set."; echo "$USAGE"; exit 1; fi
if [ -z "$COLLECTIVE" ]; then echo "Error: COLLECTIVE parameter not set."; echo "$USAGE"; exit 1; fi
if [ -z "$PARCELPORT" ]; then echo "Error: Parcelport parameter not set."; echo "$USAGE"; exit 1; fi
# Check that it is one of the known parcelports (openshmem and gasnet need the HPX with all parcelports)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/parcelport.sh"
parcelport_check "$PARCELPORT" || exit 1

# Sizes and runs (SMOKE=1: small preset; the variables override both)
LOOP=$(bench_value LOOP 10 1)
STRONG_SIZE=$(bench_value STRONG_SIZE 16384 1024)
WEAK_SIZE=$(bench_value WEAK_SIZE 512 64)
SIZE_NODES=$(bench_value SIZE_NODES 4 2)
SIZE_POW_START=$(bench_value SIZE_POW_START 10 6)
SIZE_POW_STOP=$(bench_value SIZE_POW_STOP 14 7)

################################################################################
# Directories: the HPX-FFT results of one parcelport in $RESULT_DIR (default .../distributed_benchmark_on_<partition>/
# <parcelport>), the references, which do not depend on the parcelport, in $REFERENCE_DIR (default .../reference)
################################################################################
RESULT_BASE=$TOP_DIR/distributed_benchmark_on_$PARTITION
RESULT_DIR=${RESULT_DIR:-$RESULT_BASE/$PARCELPORT}
REFERENCE_DIR=${REFERENCE_DIR:-$RESULT_BASE/reference}
RESULT_DIR=$(realpath -m "$RESULT_DIR")      # the studies cd into their directories: keep the paths absolute
REFERENCE_DIR=$(realpath -m "$REFERENCE_DIR")
SCRIPT_DIR=$TOP_DIR/benchmark/sbatch_scripts

################################################################################
# Strong scaling
################################################################################
if want_study strong; then
  enter_dir $RESULT_DIR strong
  for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
    echo "Running executable: $EXE"
    $SCRIPT_DIR/run_hpxfft_strong_distributed.sh \
      $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $STRONG_SIZE $COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT
  done
  if references_wanted $REFERENCE_DIR strong 2d; then
    enter_dir $REFERENCE_DIR strong
    for EXE in "${FFTW_EXECUTABLES[@]}"; do
      echo "Running executable: $EXE"
      $SCRIPT_DIR/run_fftw_strong_distributed.sh \
        $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $STRONG_SIZE $THREADS $LOOP $PARTITION
    done
    for EXE in "${HEFFTE_EXECUTABLES[@]}"; do
      [[ -x "$EXE" ]] || { echo "Skipping $EXE (not built)"; continue; }
      echo "Running executable: $EXE"
      $SCRIPT_DIR/run_heffte_strong_distributed.sh \
        $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $STRONG_SIZE $HEFFTE_RANKS_PER_NODE $LOOP $PARTITION
    done
    references_done $REFERENCE_DIR strong 2d
  fi
fi

################################################################################
# Weak scaling: nx = WEAK_SIZE x nodes, ny = WEAK_SIZE
################################################################################
if want_study weak; then
  enter_dir $RESULT_DIR weak
  for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
    echo "Running executable: $EXE"
    $SCRIPT_DIR/run_hpxfft_weak_distributed.sh \
      $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $WEAK_SIZE $COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT
  done
  if references_wanted $REFERENCE_DIR weak 2d; then
    enter_dir $REFERENCE_DIR weak
    for EXE in "${FFTW_EXECUTABLES[@]}"; do
      echo "Running executable: $EXE"
      $SCRIPT_DIR/run_fftw_weak_distributed.sh \
        $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $WEAK_SIZE $THREADS $LOOP $PARTITION
    done
    for EXE in "${HEFFTE_EXECUTABLES[@]}"; do
      [[ -x "$EXE" ]] || { echo "Skipping $EXE (not built)"; continue; }
      echo "Running executable: $EXE"
      $SCRIPT_DIR/run_heffte_weak_distributed.sh \
        $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $WEAK_SIZE $HEFFTE_RANKS_PER_NODE $LOOP $PARTITION
    done
    references_done $REFERENCE_DIR weak 2d
  fi
fi

################################################################################
# Problem size scaling on SIZE_NODES nodes
################################################################################
if want_study size; then
  enter_dir $RESULT_DIR size
  for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
    echo "Running executable: $EXE"
    $SCRIPT_DIR/run_hpxfft_size_distributed.sh \
      $EXE $FFTW_PLAN $SIZE_NODES $SIZE_POW_START $SIZE_POW_STOP $COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT
  done
  if references_wanted $REFERENCE_DIR size 2d; then
    enter_dir $REFERENCE_DIR size
    for EXE in "${FFTW_EXECUTABLES[@]}"; do
      echo "Running executable: $EXE"
      $SCRIPT_DIR/run_fftw_size_distributed.sh \
        $EXE $FFTW_PLAN $SIZE_NODES $SIZE_POW_START $SIZE_POW_STOP $THREADS $LOOP $PARTITION
    done
    for EXE in "${HEFFTE_EXECUTABLES[@]}"; do
      [[ -x "$EXE" ]] || { echo "Skipping $EXE (not built)"; continue; }
      echo "Running executable: $EXE"
      $SCRIPT_DIR/run_heffte_size_distributed.sh \
        $EXE $FFTW_PLAN $SIZE_NODES $SIZE_POW_START $SIZE_POW_STOP $HEFFTE_RANKS_PER_NODE $LOOP $PARTITION
    done
    references_done $REFERENCE_DIR size 2d
  fi
fi

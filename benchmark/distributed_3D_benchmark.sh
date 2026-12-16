#!/usr/bin/bash
# Benchmark script for distributed memory, 3D
# Runs one benchmark after the other in the foreground (each step is an srun from this shell, not an sbatch job):
# start it in tmux/screen or with nohup, it takes hours.
# $1: FFTW planning flag (estimate/measure)
# $2: Collective (scatter/all_to_all) for the slab runs; the pencil runs use PENCIL_COLLECTIVE (default scatter_async)
# $3: HPX Parcelport (tcp/mpi/lci/lcw/openshmem/gasnet)
#
# Studies (STUDIES, default strong,weak,size), each for the slab and the pencil decomposition:
#   strong  fixed size, 1 to 2^NODES_POW nodes (slab), 1^2 to END_NODES^2 nodes (pencil)
#   weak    the work per node stays constant (slab: nx grows with the nodes; pencil: nx and ny grow with the root of the nodes)
#   size    fixed number of nodes (SIZE_NODES), sizes 2^SIZE_POW_START to 2^SIZE_POW_STOP
# Other variables: SMOKE=1 (small sizes, 1 run), DRY_RUN=1 (print the launch lines only), LOOP, REFERENCES=1/0 (force/skip the FFTW
# MPI, P3DFFT++ and heFFT runs, which do not depend on the parcelport), RESULT_DIR (see below).
################################################################################
# Config
################################################################################
TOP_DIR=$(pwd)
EXAMPLES_DIR=$TOP_DIR/examples
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
export BENCH_RUN_ID=${BENCH_RUN_ID:-$(date +%s%N)}  # see header_for in common.sh

# HPX-FFT implementations
HPXFFT_EXECUTABLES=(
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_distributed_loop_3d_slab"
)
HPXFFT_PENCIL_EXE="$EXAMPLES_DIR/hpxfft/build/hpxfft_distributed_loop_3d_pencil"
# FFTW implementations
FFTW_EXECUTABLES=(
    "$EXAMPLES_DIR/fftw/build/fftw_mpi_omp_3d"
    "$EXAMPLES_DIR/fftw/build/fftw_mpi_threads_3d"
)
# P3DFFT++ (slab: process grid 1 x P, pencil: P1 x P2)
P3DFFT_EXE="$EXAMPLES_DIR/p3dfft/build/p3dfft_mpi_omp"
# heFFT reference (built when heFFT is found): one MPI rank per core, heFFT is not threaded
HEFFTE_EXECUTABLES=(
    "$EXAMPLES_DIR/heffte/build/heffte_mpi_3d"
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
    START_NODES=${START_NODES:-1}
    END_NODES=${END_NODES:-4}
    module load gcc/14.2.0
else
    echo "Hostname is $HOSTNAME — no action taken."
    exit 1
fi

USAGE="Usage: distributed_3D_benchmark.sh estimate/measure scatter/all_to_all tcp/mpi/lci/lcw/openshmem/gasnet"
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
STRONG_SIZE=$(bench_value STRONG_SIZE 512 64)
PENCIL_SIZE=$(bench_value PENCIL_SIZE 576 96)
WEAK_SIZE=$(bench_value WEAK_SIZE 512 64)
SIZE_NODES=$(bench_value SIZE_NODES 4 4)
SIZE_POW_START=$(bench_value SIZE_POW_START 6 5)
SIZE_POW_STOP=$(bench_value SIZE_POW_STOP 10 6)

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

# The pencil runs use 4 localities per node with THREADS / 4 threads each and the scatter_async exchange: faster than one
# locality per node and the plain scatter (3072^3 on 9 nodes: 4.5 s against 5.7 s). nodes = i^2 gives (2 i)^2 localities.
# PENCIL_LOCALITIES_PER_NODE=1 and PENCIL_COLLECTIVE=$COLLECTIVE restore the previous setup. The openshmem and gasnet
# launchers start one locality per node, so they default to 1. The collective argument ($2) does not apply to the pencil.
case "$PARCELPORT" in
  openshmem | gasnet) PENCIL_LOCALITIES_PER_NODE=${PENCIL_LOCALITIES_PER_NODE:-1} ;;
  *) PENCIL_LOCALITIES_PER_NODE=${PENCIL_LOCALITIES_PER_NODE:-4} ;;
esac
PENCIL_COLLECTIVE=${PENCIL_COLLECTIVE:-scatter_async}
hpx_pencil() { # extra environment first, then the arguments of the pencil run script
    LOCALITIES_PER_NODE=$PENCIL_LOCALITIES_PER_NODE "$@"
}

################################################################################
# Strong scaling
################################################################################
if want_study strong; then
  enter_dir $RESULT_DIR strong
  echo "Strong scaling: slab"
  for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
    echo "Running executable: $EXE"
    $SCRIPT_DIR/run_hpxfft_strong_distributed.sh \
      $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $STRONG_SIZE $COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT
  done
  echo "Strong scaling: pencil"
  echo "Running executable: $HPXFFT_PENCIL_EXE"
  hpx_pencil $SCRIPT_DIR/run_hpxfft_pencil_strong_distributed.sh \
    $HPXFFT_PENCIL_EXE $FFTW_PLAN $START_NODES $END_NODES $PENCIL_SIZE $PENCIL_COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT

  if references_wanted $REFERENCE_DIR strong 3d; then
    enter_dir $REFERENCE_DIR strong
    for EXE in "${FFTW_EXECUTABLES[@]}"; do
      echo "Running executable: $EXE"
      $SCRIPT_DIR/run_fftw_strong_distributed.sh \
        $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $STRONG_SIZE $THREADS $LOOP $PARTITION
    done
    echo "Running executable: $P3DFFT_EXE (slab)"
    $SCRIPT_DIR/run_p3dfft_slab_strong_distributed.sh \
      $P3DFFT_EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $STRONG_SIZE $THREADS $LOOP $PARTITION
    echo "Running executable: $P3DFFT_EXE (pencil)"
    $SCRIPT_DIR/run_p3dfft_strong_distributed.sh \
      $P3DFFT_EXE $FFTW_PLAN $START_NODES $END_NODES $PENCIL_SIZE $THREADS $LOOP $PARTITION
    # heFFT (skipped when it was not built): slab, then pencil in the same runtime file (ndim = 1, 2)
    for EXE in "${HEFFTE_EXECUTABLES[@]}"; do
      [[ -x "$EXE" ]] || { echo "Skipping $EXE (not built)"; continue; }
      echo "Running executable: $EXE (slab)"
      $SCRIPT_DIR/run_heffte_strong_distributed.sh \
        $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $STRONG_SIZE $HEFFTE_RANKS_PER_NODE $LOOP $PARTITION
      echo "Running executable: $EXE (pencil)"
      $SCRIPT_DIR/run_heffte_pencil_strong_distributed.sh \
        $EXE $FFTW_PLAN $START_NODES $END_NODES $PENCIL_SIZE $HEFFTE_RANKS_PER_NODE $LOOP $PARTITION
    done
    references_done $REFERENCE_DIR strong 3d
  fi
fi

################################################################################
# Weak scaling: slab with nx = WEAK_SIZE x nodes, pencil with nx = ny = PENCIL_SIZE x root of the nodes
################################################################################
if want_study weak; then
  enter_dir $RESULT_DIR weak
  echo "Weak scaling: slab"
  for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
    echo "Running executable: $EXE"
    $SCRIPT_DIR/run_hpxfft_weak_distributed.sh \
      $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $WEAK_SIZE $COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT
  done
  echo "Weak scaling: pencil"
  echo "Running executable: $HPXFFT_PENCIL_EXE"
  SCALING=weak hpx_pencil $SCRIPT_DIR/run_hpxfft_pencil_strong_distributed.sh \
    $HPXFFT_PENCIL_EXE $FFTW_PLAN $START_NODES $END_NODES $PENCIL_SIZE $PENCIL_COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT

  if references_wanted $REFERENCE_DIR weak 3d; then
    enter_dir $REFERENCE_DIR weak
    for EXE in "${FFTW_EXECUTABLES[@]}"; do
      echo "Running executable: $EXE"
      $SCRIPT_DIR/run_fftw_weak_distributed.sh \
        $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $WEAK_SIZE $THREADS $LOOP $PARTITION
    done
    echo "Running executable: $P3DFFT_EXE (slab)"
    $SCRIPT_DIR/run_p3dfft_slab_weak_distributed.sh \
      $P3DFFT_EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $WEAK_SIZE $THREADS $LOOP $PARTITION
    echo "Running executable: $P3DFFT_EXE (pencil)"
    SCALING=weak $SCRIPT_DIR/run_p3dfft_strong_distributed.sh \
      $P3DFFT_EXE $FFTW_PLAN $START_NODES $END_NODES $PENCIL_SIZE $THREADS $LOOP $PARTITION
    for EXE in "${HEFFTE_EXECUTABLES[@]}"; do
      [[ -x "$EXE" ]] || { echo "Skipping $EXE (not built)"; continue; }
      echo "Running executable: $EXE (slab)"
      $SCRIPT_DIR/run_heffte_weak_distributed.sh \
        $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $WEAK_SIZE $HEFFTE_RANKS_PER_NODE $LOOP $PARTITION
      echo "Running executable: $EXE (pencil)"
      SCALING=weak $SCRIPT_DIR/run_heffte_pencil_strong_distributed.sh \
        $EXE $FFTW_PLAN $START_NODES $END_NODES $PENCIL_SIZE $HEFFTE_RANKS_PER_NODE $LOOP $PARTITION
    done
    references_done $REFERENCE_DIR weak 3d
  fi
fi

################################################################################
# Problem size scaling on SIZE_NODES nodes (a square number for the pencil)
################################################################################
if want_study size; then
  enter_dir $RESULT_DIR size
  echo "Size scaling: slab"
  for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
    echo "Running executable: $EXE"
    $SCRIPT_DIR/run_hpxfft_size_distributed.sh \
      $EXE $FFTW_PLAN $SIZE_NODES $SIZE_POW_START $SIZE_POW_STOP $COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT
  done
  echo "Size scaling: pencil"
  echo "Running executable: $HPXFFT_PENCIL_EXE"
  hpx_pencil $SCRIPT_DIR/run_hpxfft_size_distributed.sh \
    $HPXFFT_PENCIL_EXE $FFTW_PLAN $SIZE_NODES $SIZE_POW_START $SIZE_POW_STOP $PENCIL_COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT

  if references_wanted $REFERENCE_DIR size 3d; then
    enter_dir $REFERENCE_DIR size
    for EXE in "${FFTW_EXECUTABLES[@]}"; do
      echo "Running executable: $EXE"
      $SCRIPT_DIR/run_fftw_size_distributed.sh \
        $EXE $FFTW_PLAN $SIZE_NODES $SIZE_POW_START $SIZE_POW_STOP $THREADS $LOOP $PARTITION
    done
    for NDIM in 1 2; do
      echo "Running executable: $P3DFFT_EXE (ndim $NDIM)"
      P3DFFT_NDIM=$NDIM $SCRIPT_DIR/run_p3dfft_size_distributed.sh \
        $P3DFFT_EXE $FFTW_PLAN $SIZE_NODES $SIZE_POW_START $SIZE_POW_STOP $THREADS $LOOP $PARTITION
    done
    for EXE in "${HEFFTE_EXECUTABLES[@]}"; do
      [[ -x "$EXE" ]] || { echo "Skipping $EXE (not built)"; continue; }
      for NDIM in 1 2; do
        echo "Running executable: $EXE (ndim $NDIM)"
        HEFFTE_NDIM=$NDIM $SCRIPT_DIR/run_heffte_size_distributed.sh \
          $EXE $FFTW_PLAN $SIZE_NODES $SIZE_POW_START $SIZE_POW_STOP $HEFFTE_RANKS_PER_NODE $LOOP $PARTITION
      done
    done
    references_done $REFERENCE_DIR size 3d
  fi
fi

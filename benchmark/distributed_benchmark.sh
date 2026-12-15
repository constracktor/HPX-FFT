#!/usr/bin/bash
# Benchmark script for distributed memory
# Runs one benchmark after the other in the foreground (each step is an srun from this shell, not an sbatch job):
# start it in tmux/screen or with nohup, it takes hours.
# $1: FFTW planning flag (estimate/measure)
# $2: Collective (scatter/all_to_all)
# $3: HPX Parcelport (tcp/mpi/lci/lcw/openshmem/gasnet)
################################################################################
# Config
################################################################################
TOP_DIR=$(pwd)
EXAMPLES_DIR=$TOP_DIR/examples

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
    NODES_POW=${NODES_POW:-4}
    THREADS=48
    module load gcc/14.2.0
else
    echo "Hostname is $HOSTNAME — no action taken."
    exit 1
fi
NODES=$((2**NODES_POW))

# Set FFTW planning
FFTW_PLAN=$1
# Check if FFTW_PLAN was provided
if [ -z "$FFTW_PLAN" ]; then
    echo "Error: FFTW_PLAN parameter not set."
    echo "Usage: distributed_benchmark.sh estimate/measure scatter/all_to_all tcp/mpi/lci/lcw/openshmem/gasnet"
    exit 1
fi
# Set Collective
COLLECTIVE=$2
# Check if COLLECITVE was provided
if [ -z "$COLLECTIVE" ]; then
    echo "Error: COLLECTIVE parameter not set."
    echo "Usage: distributed_benchmark.sh estimate/measure scatter/all_to_all tcp/mpi/lci/lcw/openshmem/gasnet"
    exit 1
fi
# Set HPX Parcelport
PARCELPORT=$3
# Check if COLLECITVE was provided
if [ -z "$PARCELPORT" ]; then
    echo "Error: Parcelport parameter not set."
    echo "Usage: distributed_benchmark.sh estimate/measure scatter/all_to_all tcp/mpi/lci/lcw/openshmem/gasnet"
    exit 1
fi
# Check that it is one of the known parcelports (openshmem and gasnet need the HPX with all parcelports, see docs/parcelports.md)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/parcelport.sh"
parcelport_check "$PARCELPORT" || exit 1

################################################################################
# Run benchmarks
################################################################################
# The runtime files do not name the parcelport: use one RESULT_DIR per parcelport when running several
RESULT_DIR=${RESULT_DIR:-$TOP_DIR/distributed_benchmark_on_$PARTITION}
# REFERENCES=0 skips the FFTW MPI runs (they do not depend on the parcelport)
REFERENCES=${REFERENCES:-1}
SCRIPT_DIR=$TOP_DIR/benchmark/sbatch_scripts

################################################################################
# Strong scaling
# Directories
mkdir -p $RESULT_DIR/strong_scaling/runtimes
mkdir -p $RESULT_DIR/strong_scaling/plans
cd $RESULT_DIR/strong_scaling

# Config
LOOP=10
BASE_SIZE=16384
START_NODES_POW=${START_NODES_POW:-0}

# Loop over HPX-FFT executables
RUN_SCRIPT="$SCRIPT_DIR/run_hpxfft_strong_distributed.sh"
for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
  echo "Running executable: $EXE"

  $RUN_SCRIPT \
    $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $BASE_SIZE $COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT
done

if [[ "$REFERENCES" == "1" ]]; then
  # Loop over FFTW executables
  RUN_SCRIPT="$SCRIPT_DIR/run_fftw_strong_distributed.sh"
  # Loop over executables
  for EXE in "${FFTW_EXECUTABLES[@]}"; do
    echo "Running executable: $EXE"

    $RUN_SCRIPT \
      $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $BASE_SIZE $THREADS $LOOP $PARTITION
  done

  # Loop over heFFT executables (skipped when heFFT was not built)
  RUN_SCRIPT="$SCRIPT_DIR/run_heffte_strong_distributed.sh"
  for EXE in "${HEFFTE_EXECUTABLES[@]}"; do
    [[ -x "$EXE" ]] || { echo "Skipping $EXE (not built)"; continue; }
    echo "Running executable: $EXE"

    $RUN_SCRIPT \
      $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $BASE_SIZE $HEFFTE_RANKS_PER_NODE $LOOP $PARTITION
  done
fi

################################################################################
# Weak scaling
# Directories
mkdir -p $RESULT_DIR/weak_scaling/runtimes
mkdir -p $RESULT_DIR/weak_scaling/plans
cd $RESULT_DIR/weak_scaling

# Config
LOOP=10
BASE_SIZE=512
START_THREAD_POW=0

# Loop over HPX-FFT executables
RUN_SCRIPT="$SCRIPT_DIR/run_hpxfft_weak_distributed.sh"
for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
  echo "Running executable: $EXE"

  $RUN_SCRIPT \
    $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $BASE_SIZE $COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT
done

if [[ "$REFERENCES" == "1" ]]; then
  # Loop over FFTW executables
  RUN_SCRIPT="$SCRIPT_DIR/run_fftw_weak_distributed.sh"
  # Loop over executables
  for EXE in "${FFTW_EXECUTABLES[@]}"; do
    echo "Running executable: $EXE"

    $RUN_SCRIPT \
      $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $BASE_SIZE $THREADS $LOOP $PARTITION
  done

  # Loop over heFFT executables (skipped when heFFT was not built)
  RUN_SCRIPT="$SCRIPT_DIR/run_heffte_weak_distributed.sh"
  for EXE in "${HEFFTE_EXECUTABLES[@]}"; do
    [[ -x "$EXE" ]] || { echo "Skipping $EXE (not built)"; continue; }
    echo "Running executable: $EXE"

    $RUN_SCRIPT \
      $EXE $FFTW_PLAN $START_NODES_POW $NODES_POW $BASE_SIZE $HEFFTE_RANKS_PER_NODE $LOOP $PARTITION
  done
fi

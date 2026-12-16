#!/usr/bin/bash
# Benchmark script for shared memory 
# $1: FFTW planning flag (estimate/measure)
################################################################################
# Config
################################################################################
TOP_DIR=$(pwd)
EXAMPLES_DIR=$TOP_DIR/examples
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

# HPX-FFT implementations
HPXFFT_EXECUTABLES=(
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_shared_naive_2d"
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_shared_opt_2d"
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_shared_sync_2d"
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_shared_loop_2d"
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_distributed_loop_2d" 
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_shared_agas_2d"
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_distributed_agas_2d"
)
# FFTW implementations
FFTW_EXECUTABLES=(
    "$EXAMPLES_DIR/fftw/build/fftw_omp_2d"
    "$EXAMPLES_DIR/fftw/build/fftw_threads_2d"
    "$EXAMPLES_DIR/fftw/build/fftw_mpi_omp_2d"
    "$EXAMPLES_DIR/fftw/build/fftw_mpi_threads_2d"
)

# Get current hostname
HOSTNAME=$(hostname -s)
# BENCH_TARGET=nasrin: run on the 128 core node nasrin0 (AMD EPYC 7763) from the same login host
if [[ "$BENCH_TARGET" == "nasrin" ]]; then
    PARTITION=cuda-A100-amd
    THREAD_POW=$(bench_value THREAD_POW 7 2)
    module load gcc/14.2.0
elif [[ "$HOSTNAME" == "rostam1" ]]; then
    PARTITION=buran
    THREAD_POW=$(bench_value THREAD_POW 5 2)
    module load gcc/14.2.0
else
    echo "Hostname is $HOSTNAME — no action taken."
    exit 1
fi
THREADS=$((2**$THREAD_POW))

# Set FFTW planning
FFTW_PLAN=$1
# Check if FFTW_PLAN was provided
if [ -z "$FFTW_PLAN" ]; then
    echo "Error: FFTW_PLAN parameter not set."
    echo "Usage: shared_benchmark.sh estimate/measure"
    exit 1
fi
################################################################################
# Run benchmarks
################################################################################
RESULT_DIR=${RESULT_DIR:-$TOP_DIR/shared_benchmark_on_$PARTITION}
RESULT_DIR=$(realpath -m "$RESULT_DIR")      # the studies cd into their directories: keep the path absolute
SCRIPT_DIR=$TOP_DIR/benchmark/sbatch_scripts

if want_study strong; then
################################################################################
# Strong scaling
# Directories
mkdir -p $RESULT_DIR/strong_scaling/runtimes
mkdir -p $RESULT_DIR/strong_scaling/plans
cd $RESULT_DIR/strong_scaling

# Config
LOOP=$(bench_value LOOP 10 1)
BASE_SIZE=$(bench_value STRONG_SIZE 16384 1024)
START_THREAD_POW=0

# Loop over HPX-FFT executables
RUN_SCRIPT="$SCRIPT_DIR/run_hpxfft_strong_shared.sh"
for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"

  sbatch -p $PARTITION -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $START_THREAD_POW $THREAD_POW $BASE_SIZE $LOOP
done

# Loop over FFTW executables
RUN_SCRIPT="$SCRIPT_DIR/run_fftw_strong_shared.sh"
# Loop over executables
for EXE in "${FFTW_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"

  sbatch -p $PARTITION -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $START_THREAD_POW $THREAD_POW $BASE_SIZE $LOOP
done
fi

if want_study weak; then
################################################################################
# Weak scaling
# Directories
mkdir -p $RESULT_DIR/weak_scaling/runtimes
mkdir -p $RESULT_DIR/weak_scaling/plans
cd $RESULT_DIR/weak_scaling

# Config
LOOP=$(bench_value LOOP 10 1)
BASE_SIZE=$(bench_value WEAK_SIZE 512 64)
START_THREAD_POW=0

# Loop over HPX-FFT executables
RUN_SCRIPT="$SCRIPT_DIR/run_hpxfft_weak_shared.sh"
for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"

  sbatch -p $PARTITION -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $START_THREAD_POW $THREAD_POW $BASE_SIZE $LOOP
done

# Loop over FFTW executables
RUN_SCRIPT="$SCRIPT_DIR/run_fftw_weak_shared.sh"
# Loop over executables
for EXE in "${FFTW_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"

  sbatch -p $PARTITION -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $START_THREAD_POW $THREAD_POW $BASE_SIZE $LOOP
done
fi

if want_study size; then
################################################################################
# Problem size scaling
# Directories
mkdir -p $RESULT_DIR/size_scaling/runtimes
mkdir -p $RESULT_DIR/size_scaling/plans
cd $RESULT_DIR/size_scaling

# Config
LOOP=$(bench_value LOOP 10 1)
START_SIZE_POW=$(bench_value SIZE_POW_START 3 3)
STOP_SIZE_POW=$(bench_value SIZE_POW_STOP 16 7)
# Loop over HPX-FFT executables
RUN_SCRIPT="$SCRIPT_DIR/run_hpxfft_size_shared.sh"
for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"
 
  sbatch -p $PARTITION -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $THREADS $START_SIZE_POW $STOP_SIZE_POW $LOOP
done

# Loop over FFTW executables
RUN_SCRIPT="$SCRIPT_DIR/run_fftw_size_shared.sh"
# Loop over executables
for EXE in "${FFTW_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"
 
  sbatch -p $PARTITION -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $THREADS $START_SIZE_POW $STOP_SIZE_POW $LOOP
done
fi

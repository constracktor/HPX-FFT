##!/usr/bin/bash
# Benchmark script for shared memory 
# $1: FFTW planning flag (estimate/measure)
################################################################################
# Config
################################################################################
TOP_DIR=$(pwd)
EXAMPLES_DIR=$TOP_DIR/examples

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
    THREAD_POW=7
    NODE=nasrin0
elif [[ "$HOSTNAME" == "rostam1" ]]; then
    PARTITION=buran
    THREAD_POW=5
    NODE=buran01
    module load gcc/14.2.0
elif [[ "$HOSTNAME" == "login1" ]]; then
    PARTITION=short
    THREAD_POW=5
    NODE=fj001
elif [[ "$HOSTNAME" == "ipvsmisc" ]]; then
    PARTITION=epyc
    THREAD_POW=7
    NODE=ipvs-epyc1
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
RESULT_DIR=$TOP_DIR/shared_benchmark_on_$PARTITION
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
START_THREAD_POW=0

# Loop over HPX-FFT executables
RUN_SCRIPT="$SCRIPT_DIR/run_hpxfft_strong_shared.sh"
for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"

  sbatch -p $PARTITION -w $NODE -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $START_THREAD_POW $THREAD_POW $BASE_SIZE $LOOP
done

# Loop over FFTW executables
RUN_SCRIPT="$SCRIPT_DIR/run_fftw_strong_shared.sh"
# Loop over executables
for EXE in "${FFTW_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"

  sbatch -p $PARTITION -w $NODE -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $START_THREAD_POW $THREAD_POW $BASE_SIZE $LOOP
done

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
RUN_SCRIPT="$SCRIPT_DIR/run_hpxfft_weak_shared.sh"
for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"

  sbatch -p $PARTITION -w $NODE -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $START_THREAD_POW $THREAD_POW $BASE_SIZE $LOOP
done

# Loop over FFTW executables
RUN_SCRIPT="$SCRIPT_DIR/run_fftw_weak_shared.sh"
# Loop over executables
for EXE in "${FFTW_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"

  sbatch -p $PARTITION -w $NODE -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $START_THREAD_POW $THREAD_POW $BASE_SIZE $LOOP
done

################################################################################
# Problem size scaling
# Directories
mkdir -p $RESULT_DIR/size_scaling/runtimes
mkdir -p $RESULT_DIR/size_scaling/plans
cd $RESULT_DIR/size_scaling

# Config
LOOP=10
START_SIZE_POW=3
STOP_SIZE_POW=16
# Loop over HPX-FFT executables
RUN_SCRIPT="$SCRIPT_DIR/run_hpxfft_size_shared.sh"
for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"
 
  sbatch -p $PARTITION -w $NODE -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $THREADS $START_SIZE_POW $STOP_SIZE_POW $LOOP
done

# Loop over FFTW executables
RUN_SCRIPT="$SCRIPT_DIR/run_fftw_size_shared.sh"
# Loop over executables
for EXE in "${FFTW_EXECUTABLES[@]}"; do
  echo "Submitting job for executable: $EXE"
 
  sbatch -p $PARTITION -w $NODE -N 1 -n 1 -c $THREADS \
    $RUN_SCRIPT \
    $EXE $FFTW_PLAN $THREADS $START_SIZE_POW $STOP_SIZE_POW $LOOP
done

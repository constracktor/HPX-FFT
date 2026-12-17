#!/usr/bin/bash
# Benchmark script for message size scaling between two nodes
# Runs one benchmark after the other in the foreground (each step is an srun from this shell, not an sbatch job):
# start it in tmux/screen or with nohup, it takes hours.
# $1: Collective (scatter/all_to_all)
# $2: HPX Parcelport (tcp/mpi/lci/lcw/openshmem/gasnet)
################################################################################
# Config
################################################################################
TOP_DIR=$(pwd)
EXAMPLES_DIR=$TOP_DIR/examples
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

# HPX-FFT implementations
HPXFFT_EXECUTABLES=(
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_distributed_loop_2d"
    # the 2D agas component needs ny / 2 + 1 divisible by the number of localities: the run scripts use ny = size - 2
    "$EXAMPLES_DIR/hpxfft/build/hpxfft_distributed_agas_2d"
)

# Get current hostname
HOSTNAME=$(hostname -s)
if [[ "$HOSTNAME" == "rostam1" || ( "${HPXFFT_IN_ALLOCATION:-0}" == "1" && "${SLURM_JOB_PARTITION:-}" == "buran" ) ]]; then
    PARTITION=buran
    THREADS=48
    module load gcc/14.2.0
else
    echo "Hostname is $HOSTNAME — no action taken."
    exit 1
fi

# Set Collective
COLLECTIVE=$1
# Check if COLLECITVE was provided
if [ -z "$COLLECTIVE" ]; then
    echo "Error: COLLECTIVE parameter not set."
    echo "Usage: message_benchmark.sh scatter/all_to_all"
    exit 1
fi
# Set HPX Parcelport
PARCELPORT=$2
# Check if COLLECITVE was provided
if [ -z "$PARCELPORT" ]; then
    echo "Error: Parcelport parameter not set."
    echo "Usage: message_benchmark.sh scatter/all_to_all tcp/mpi/lci/lcw/openshmem/gasnet"
    exit 1
fi
# Check that it is one of the known parcelports (openshmem and gasnet need the HPX with all parcelports)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/parcelport.sh"
parcelport_check "$PARCELPORT" || exit 1
################################################################################
# Run benchmarks
################################################################################
RESULT_DIR=${RESULT_DIR:-$TOP_DIR/message_benchmark_on_$PARTITION/$PARCELPORT}
RESULT_DIR=$(realpath -m "$RESULT_DIR")      # the studies cd into their directories: keep the path absolute
SCRIPT_DIR=$TOP_DIR/benchmark/sbatch_scripts

################################################################################
# Directories
mkdir -p $RESULT_DIR/runtimes
mkdir -p $RESULT_DIR/plans
cd $RESULT_DIR

# Config
LOOP=$(bench_value LOOP 10 1)
BASE_SIZE=$(bench_value BASE_SIZE 128 128)
STOP_POW=$(bench_value STOP_POW 5 1)

# Loop over HPX-FFT executables
RUN_SCRIPT="$SCRIPT_DIR/run_hpxfft_message_size.sh"
for EXE in "${HPXFFT_EXECUTABLES[@]}"; do
  echo "Running executable: $EXE"

    $RUN_SCRIPT \
    $EXE $BASE_SIZE $STOP_POW $COLLECTIVE $THREADS $LOOP $PARTITION $PARCELPORT
done

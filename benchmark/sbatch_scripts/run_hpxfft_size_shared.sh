#!/bin/bash
#SBATCH --job-name=hpxfft_job          # Job name
#SBATCH --output=hpxfft_job_%A.log        # Standard output
#SBATCH --error=hpxfft_error_%A.log    # Error Log
#SBATCH --mail-type=NONE               # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --time=2:00:00                 # Time limit hrs:min:sec
#SBATCH --exclusive                    # Exclusive ressource access

# Benchmark script for shared memory problem size scaling
# $1: Executable name
# $2: FFTW planning flag (estimate/measure)
# $3: Number of cores
# $4: Starting size power
# $5: Stopping size power
# $6: Number of runs

# Log Info
pwd; hostname; date
# Interleave the memory pages over the NUMA domains as a safety net: pages that one thread touches first would all sit in
# one domain (up to 10x slower at large sizes). Disable with NUMA_INTERLEAVE=0.
NUMA=""
if [[ "${NUMA_INTERLEAVE:-1}" == "1" ]] && command -v numactl >/dev/null 2>&1; then
    NUMA="numactl --interleave=all"
fi
# FFTW wisdom: with measure/patient/exhaustive the first run of a configuration (example, size, threads, ranks) saves
# its wisdom in $WISDOM_DIR and the repeats load it, so every repeat uses the same plans and does not plan again. The
# directory must be on a shared file system for multi-node runs. Disable with WISDOM=0; estimate never uses wisdom.
if [[ "${WISDOM:-1}" == "1" && "$2" != "estimate" ]]; then
    export FFTW_WISDOM_DIR="${WISDOM_DIR:-$PWD/wisdom}"
fi
# Parameters
THREADS=$3
POW_START=$4
POW_STOP=$5
LOOP=$6
# Get run command
COMMAND="srun -N 1 -n 1 -c $THREADS $NUMA"
EXECUTABLE=$1
ARGUMENTS="--nx=$((2**POW_START)) --ny=$((2**POW_START)) --plan=$2"
if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then
    ARGUMENTS="--nx=$((2**POW_START)) --ny=$((2**POW_START)) --nz=$((2**POW_START)) --plan=$2"
fi
# the large sizes start one task per row: with guard pages the thread stacks exceed vm.max_map_count (HPX then hangs)
EXTRA_ARGS="--hpx:ini=hpx.stacks.use_guard_pages=0"
# Problem size scaling loop from 2^pow_start to 2^pow_stop
$COMMAND $EXECUTABLE $ARGUMENTS $EXTRA_ARGS --header=true
for (( j=1; j<$LOOP; j=j+1 ))
do
    $COMMAND $EXECUTABLE $ARGUMENTS $EXTRA_ARGS
done
for (( i=2**($POW_START+1); i<=2**$POW_STOP; i=i*2 ))
do
    ARGUMENTS="--nx=$i --ny=$i --plan=$2"
    if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then
        ARGUMENTS="--nx=$i --ny=$i --nz=$i --plan=$2"
    fi
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        $COMMAND $EXECUTABLE $ARGUMENTS $EXTRA_ARGS
    done
done
# Log Info
date

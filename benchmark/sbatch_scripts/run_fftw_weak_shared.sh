#!/bin/bash
#SBATCH --job-name=fftw_job          # Job name
#SBATCH --output=fftw_job_%A.log        # Standard output
#SBATCH --error=fftw_error_%A.log    # Error Log
#SBATCH --mail-type=NONE                # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --time=2:00:00                 # Time limit hrs:min:sec
#SBATCH --exclusive                     # Exclusive ressource access

# Benchmark script for shared memory weak scaling
# $1: Executable name
# $2: FFTW planning flag (estimate/measure)
# $3: Starting number of cores
# $4: Stopping number of cores
# $5: Base size
# $6: Number of runs

# Log Info
pwd; hostname; date
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"
# Interleave the memory pages over the NUMA domains as a safety net: pages that one thread touches first would all sit in
# one domain (up to 10x slower at large sizes). Disable with NUMA_INTERLEAVE=0.
numa_setup 1
# FFTW wisdom: with measure/patient/exhaustive the first run of a configuration (example, size, threads, ranks) saves
# its wisdom in $WISDOM_DIR and the repeats load it, so every repeat uses the same plans and does not plan again. The
# directory must be on a shared file system for multi-node runs. Disable with WISDOM=0; estimate never uses wisdom.
wisdom_setup "$2"
# Pin OpenMP threads to cores (inside the CPUs Slurm gives each task)
omp_pin
# Parameters
POW_START=$3
POW_STOP=$4
BASE_SIZE=$5
LOOP=$6
# Get run command
COMMAND="srun -N 1 -n 1 -c $((2**POW_START)) $NUMA"
EXECUTABLE=$1
require_exe "$EXECUTABLE"
# weak scaling: nx = BASE_SIZE x cores, ny (and nz) stay BASE_SIZE, so the work per core is constant
ARGUMENTS="$((BASE_SIZE*2**POW_START)) $BASE_SIZE $2"
if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then
    ARGUMENTS="$((BASE_SIZE*2**POW_START)) $BASE_SIZE $BASE_SIZE $2"
fi
# Weak scaling loop from 2^pow_start to 2^pow_stop cores
$COMMAND $EXECUTABLE $((2**POW_START)) $ARGUMENTS 1 
for (( j=1; j<$LOOP; j=j+1 ))
do
    $COMMAND $EXECUTABLE $((2**POW_START)) $ARGUMENTS 0
done
for (( i=2**($POW_START+1); i<=2**$POW_STOP; i=i*2 ))
do
    COMMAND="srun -N 1 -n 1 -c $i $NUMA"
    ARGUMENTS="$((BASE_SIZE*i)) $BASE_SIZE $2"
    if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then
        ARGUMENTS="$((BASE_SIZE*i)) $((BASE_SIZE)) $BASE_SIZE $2"
    fi
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        $COMMAND $EXECUTABLE $i $ARGUMENTS 0
    done
done
# Log Info
date

#!/bin/bash

# Benchmark script for distributed memory problem size scaling (fixed number of nodes), FFTW MPI
# $1: Executable name
# $2: FFTW planning flag (estimate/measure)
# $3: Number of nodes
# $4: Starting size power (the first size is 2^$4)
# $5: Stopping size power
# $6: Number of threads per node
# $7: Number of runs
# $8: Partition

# Log Info
pwd; hostname; date
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"
numa_setup 1
wisdom_setup "$2"
omp_pin
# Parameters
NODES=$3
POW_START=$4
POW_STOP=$5
THREADS=$6
LOOP=$7
PARTITION=$8
# Get run command
COMMAND="srun --mpi=pmix -p $PARTITION -N $NODES -n $NODES -c $THREADS $NUMA"
EXECUTABLE=$1
require_exe "$EXECUTABLE"
HEADER=1
# Size scaling loop from 2^pow_start to 2^pow_stop
for (( p=POW_START; p<=POW_STOP; p=p+1 ))
do
    SIZE=$((2**p))
    ARGUMENTS="$SIZE $SIZE $2"
    if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then ARGUMENTS="$SIZE $SIZE $SIZE $2"; fi
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        echo 'Submiting:' $COMMAND $EXECUTABLE $THREADS $ARGUMENTS
        $COMMAND $EXECUTABLE $THREADS $ARGUMENTS $HEADER
        HEADER=0
    done
done
# Log Info
date

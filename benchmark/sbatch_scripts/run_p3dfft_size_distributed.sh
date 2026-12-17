#!/bin/bash

# Benchmark script for the P3DFFT++ reference, distributed memory problem size scaling (fixed number of nodes)
# $1: Executable name
# $2: FFTW planning flag (unused: P3DFFT++ has no plan flag; the argument keeps the call like the other size scripts)
# $3: Number of nodes
# $4: Starting size power (the first size is 2^$4)
# $5: Stopping size power
# $6: Number of threads per node
# $7: Number of runs
# $8: Partition
# P3DFFT_NDIM: dimension of the process grid, 1 slab (default) or 2 pencil (needs a square number of nodes)

# Log Info
pwd; hostname; date
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"
numa_setup 0
omp_pin
# Parameters
NODES=$3
POW_START=$4
POW_STOP=$5
THREADS=$6
LOOP=$7
PARTITION=$8
NDIM=${P3DFFT_NDIM:-1}
COMMAND="srun --mpi=pmix -p $PARTITION -N $NODES -n $NODES -c $THREADS $NUMA"
EXECUTABLE=$1
require_exe "$EXECUTABLE"
# the runtime file is shared with the other P3DFFT++ runs: write the header only once
HEADER=$(header_for runtimes/runtimes_p3dfft_mpi_omp_3d.txt)
# Size scaling loop from 2^pow_start to 2^pow_stop
for (( p=POW_START; p<=POW_STOP; p=p+1 ))
do
    SIZE=$((2**p))
    ARGUMENTS="$SIZE $SIZE $SIZE $NDIM"
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        echo 'Submiting:' $COMMAND $EXECUTABLE $THREADS $ARGUMENTS
        $COMMAND $EXECUTABLE $THREADS $ARGUMENTS $HEADER
        HEADER=0
    done
done
# Log Info
date

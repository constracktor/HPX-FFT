#!/bin/bash

# Benchmark script for the P3DFFT++ reference with the slab decomposition (process grid 1 x P, one rank per node),
# distributed memory weak scaling on 2^pow_start to 2^pow_stop nodes
# $1: Executable name
# $2: FFTW planning flag (unused: P3DFFT++ has no plan flag; the argument keeps the call like the FFTW scripts)
# $3: Starting number of nodes (power of two)
# $4: Stopping number of nodes (power of two)
# $5: Base size
# $6: Number of threads per node
# $7: Number of runs
# $8: Partition

# Log Info
pwd; hostname; date
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"
numa_setup 0
omp_pin
# Parameters
POW_START=$3
POW_STOP=$4
BASE_SIZE=$5
THREADS=$6
LOOP=$7
PARTITION=$8
EXECUTABLE=$1
require_exe "$EXECUTABLE"
# weak scaling: nz = BASE_SIZE x number of nodes, nx = ny = BASE_SIZE (the work per node stays constant)
# set_arguments n: the arguments for n nodes (the slab splits the third dimension)
set_arguments() {
    ARGUMENTS="$BASE_SIZE $BASE_SIZE $((BASE_SIZE * $1)) 1"
}
# the runtime file is shared with the P3DFFT++ pencil runs (ndim column): write the header only once
HEADER=$(header_for runtimes/runtimes_p3dfft_mpi_omp_3d.txt)
# weak scaling loop from 2^pow_start to 2^pow_stop nodes
for (( i=2**POW_START; i<=2**POW_STOP; i=i*2 ))
do
    COMMAND="srun --mpi=pmix -p $PARTITION -N $i -n $i -c $THREADS $NUMA"
    set_arguments $i
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        echo 'Submiting:' $COMMAND $EXECUTABLE $THREADS $ARGUMENTS
        $COMMAND $EXECUTABLE $THREADS $ARGUMENTS $HEADER
        HEADER=0
    done
done
# Log Info
date

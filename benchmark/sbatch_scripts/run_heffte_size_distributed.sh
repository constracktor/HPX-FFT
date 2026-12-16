#!/bin/bash

# Benchmark script for the heFFT reference, distributed memory problem size scaling (fixed number of nodes)
# $1: Executable name
# $2: FFTW planning flag (estimate/measure)
# $3: Number of nodes
# $4: Starting size power (the first size is 2^$4)
# $5: Stopping size power
# $6: Number of MPI ranks per node (heFFT is not threaded: use one rank per core)
# $7: Number of runs
# $8: Partition
# HEFFTE_NDIM (3D example): 1 slab (default), 2 pencil (the number of ranks must then allow a 2D process grid)
# HEFFTE_ALGORITHM and HEFFTE_SAME_LAYOUT: see run_heffte_strong_distributed.sh

# Log Info
pwd; hostname; date
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"
NDIM=${HEFFTE_NDIM:-1}
ALGORITHM=${HEFFTE_ALGORITHM:-p2p_plined}
SAME_LAYOUT=${HEFFTE_SAME_LAYOUT:-0}
# Parameters
NODES=$3
POW_START=$4
POW_STOP=$5
RANKS_PER_NODE=$6
LOOP=$7
PARTITION=$8
COMMAND="srun --mpi=pmix -p $PARTITION -N $NODES -n $((NODES*RANKS_PER_NODE)) --ntasks-per-node=$RANKS_PER_NODE -c 1 --cpu-bind=cores"
EXECUTABLE=$1
require_exe "$EXECUTABLE"
TAIL_ARGS="$SAME_LAYOUT $ALGORITHM"
if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then TAIL_ARGS="$NDIM $SAME_LAYOUT $ALGORITHM"; fi
# the runtime file is shared with the other runs of the example: write the header only once
HEADER=$(header_for runtimes/runtimes_$(basename $EXECUTABLE).txt)
# Size scaling loop from 2^pow_start to 2^pow_stop
for (( p=POW_START; p<=POW_STOP; p=p+1 ))
do
    SIZE=$((2**p))
    ARGUMENTS="$SIZE $SIZE $2"
    if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then ARGUMENTS="$SIZE $SIZE $SIZE $2"; fi
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        echo 'Submiting:' $COMMAND $EXECUTABLE 1 $ARGUMENTS
        $COMMAND $EXECUTABLE 1 $ARGUMENTS $HEADER $TAIL_ARGS
        HEADER=0
    done
done
# Log Info
date

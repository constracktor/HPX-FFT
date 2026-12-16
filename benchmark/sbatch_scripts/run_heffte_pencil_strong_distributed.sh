#!/bin/bash

# Benchmark script for the heFFT reference with the pencil decomposition (process grid chosen by heFFT), distributed
# memory strong scaling on NODES_START^2 to NODES_STOP^2 nodes like the HPX-FFT and P3DFFT++ pencil runs
# $1: Executable name (heffte_mpi_3d)
# $2: FFTW planning flag (estimate/measure)
# $3: Starting node count root (nodes = root^2)
# $4: Stopping node count root
# $5: Base size
# $6: Number of MPI ranks per node (heFFT is not threaded: use one rank per core, 1 thread per rank)
# $7: Number of runs
# $8: Partition

# Log Info
pwd; hostname; date
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"
# heFFT reshape algorithm (alltoallv, alltoall, p2p_plined or p2p) and layout of the result (1: the layout of the input,
# 0: transposed), see run_heffte_strong_distributed.sh
ALGORITHM=${HEFFTE_ALGORITHM:-p2p_plined}
SAME_LAYOUT=${HEFFTE_SAME_LAYOUT:-0}
# Parameters
NODES_START=$3
NODES_STOP=$4
BASE_SIZE=$5
RANKS_PER_NODE=$6
LOOP=$7
PARTITION=$8
EXECUTABLE=$1
require_exe "$EXECUTABLE"
# SCALING=weak: weak scaling, nx = ny = BASE_SIZE x i on i^2 nodes and nz = BASE_SIZE (the work per node stays constant)
SCALING=${SCALING:-strong}
# 2: pencil. The runtime file is shared with the slab runs (runtimes_heffte_mpi_3d.txt, the ndim column tells them
# apart): write the header only if the file does not exist yet.
TAIL_ARGS="2 $SAME_LAYOUT $ALGORITHM"
HEADER=$(header_for runtimes/runtimes_heffte_mpi_3d.txt)
for (( i=NODES_START; i<=NODES_STOP; i=i+1 ))
do
    NODES=$((i**2))
    if [[ "$SCALING" == "weak" ]]; then ARGUMENTS="1 $((BASE_SIZE*i)) $((BASE_SIZE*i)) $BASE_SIZE $2"
    else ARGUMENTS="1 $BASE_SIZE $BASE_SIZE $BASE_SIZE $2"; fi
    COMMAND="srun --mpi=pmix -p $PARTITION -N $NODES -n $((NODES*RANKS_PER_NODE)) --ntasks-per-node=$RANKS_PER_NODE -c 1 --cpu-bind=cores"
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        echo 'Submiting:' $COMMAND $EXECUTABLE $ARGUMENTS $HEADER $TAIL_ARGS
        $COMMAND $EXECUTABLE $ARGUMENTS $HEADER $TAIL_ARGS
        HEADER=0
    done
done
# Log Info
date

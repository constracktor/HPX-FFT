#!/bin/bash

# Benchmark script for the heFFT reference, distributed memory weak scaling
# $1: Executable name
# $2: FFTW planning flag (estimate/measure)
# $3: Starting number of nodes
# $4: Stopping number of nodes
# $5: Base size
# $6: Number of MPI ranks per node (heFFT is not threaded: use one rank per core, 1 thread per rank)
# $7: Number of runs
# $8: Partition

# Log Info
pwd; hostname; date
# heFFT decomposition of the 3D example: slab (1, like the FFTW MPI examples) or pencil (2). HEFFTE_NDIM overrides.
NDIM=${HEFFTE_NDIM:-1}
# Parameters
POW_START=$3
POW_STOP=$4
BASE_SIZE=$5
RANKS_PER_NODE=$6
LOOP=$7
PARTITION=$8
# Get run command
COMMAND="srun --mpi=pmix -p $PARTITION -N $((2**POW_START)) -n $((2**POW_START*RANKS_PER_NODE)) --ntasks-per-node=$RANKS_PER_NODE -c 1 --cpu-bind=cores"
EXECUTABLE=$1
# the 3D example takes the decomposition as last argument
NDIM_ARG=""
if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then NDIM_ARG="$NDIM"; fi
ARGUMENTS="$BASE_SIZE $BASE_SIZE $2"
if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then
    ARGUMENTS="$BASE_SIZE $BASE_SIZE $BASE_SIZE $2"
fi
# Weak scaling loop from 2^pow_start to 2^pow_stop nodes
echo 'Submiting:' $COMMAND $EXECUTABLE 1 $ARGUMENTS
$COMMAND $EXECUTABLE 1 $ARGUMENTS 1 $NDIM_ARG
for (( j=1; j<$LOOP; j=j+1 ))
do
    echo 'Submiting:' $COMMAND $EXECUTABLE 1 $ARGUMENTS
    $COMMAND $EXECUTABLE 1 $ARGUMENTS 0 $NDIM_ARG
done
for (( i=2**($POW_START+1); i<=2**$POW_STOP; i=i*2 ))
do
    COMMAND="srun --mpi=pmix -p $PARTITION -N $i -n $((i*RANKS_PER_NODE)) --ntasks-per-node=$RANKS_PER_NODE -c 1 --cpu-bind=cores"
    ARGUMENTS="$((BASE_SIZE*i)) $((BASE_SIZE*i)) $2"
    if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then
        ARGUMENTS="$((BASE_SIZE*i)) $((BASE_SIZE)) $BASE_SIZE $2"
    fi
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        echo 'Submiting:' $COMMAND $EXECUTABLE 1 $ARGUMENTS
        $COMMAND $EXECUTABLE 1 $ARGUMENTS 0 $NDIM_ARG
    done
done
# Log Info
date

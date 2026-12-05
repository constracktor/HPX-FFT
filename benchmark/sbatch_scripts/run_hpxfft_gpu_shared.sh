#!/bin/bash

# Benchmark script for the shared memory GPU FFT (one GPU): size scaling nx = ny = 2^p
# $1: Executable name (hpxfft_shared_loop_gpu_2d)
# $2: Smallest size exponent
# $3: Largest size exponent
# $4: Number of runs
# $5: Partition
# $6: Number of CPU threads (default 8)

pwd; hostname; date
POW_START=$2
POW_STOP=$3
LOOP=$4
PARTITION=$5
THREADS=${6:-8}
EXECUTABLE=$1
COMMAND="srun -p $PARTITION -N 1 -n 1 -c $THREADS --gpus-per-task=1"
for (( p=POW_START; p<=POW_STOP; p++ ))
do
    SIZE=$((2**p))
    ARGUMENTS="--nx=$SIZE --ny=$SIZE"
    echo 'Submiting:' $COMMAND $EXECUTABLE $ARGUMENTS
    # the first run of a size writes the header of the runtime file
    $COMMAND $EXECUTABLE $ARGUMENTS --header=$([ $p -eq $POW_START ] && echo true || echo false)
    for (( j=1; j<LOOP; j++ ))
    do
        $COMMAND $EXECUTABLE $ARGUMENTS
    done
done
date

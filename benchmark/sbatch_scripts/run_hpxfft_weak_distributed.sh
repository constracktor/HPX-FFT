#!/bin/bash

# Benchmark script for distributed memory strong scaling
# $1: Executable name
# $2: FFTW planning flag (estimate/measure)
# $3: Starting number of nodes
# $4: Stopping number of nodes
# $5: Base size
# $6: HPX collective (scatter/all_to_all)
# $7: Number of threads per node
# $8: Number of runs
# $9: Partition
# $10: HPX Parcelport (tcp/mpi/lci/lcw/openshmem/gasnet)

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
# Parcelport launcher (tcp/mpi/lci/lcw/openshmem/gasnet)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/parcelport.sh"
# Parameters
POW_START=$3
POW_STOP=$4
BASE_SIZE=$5
THREADS=$7
LOOP=$8
PARTITION=$9
PARCELPORT=${10}
# Get run command
OPTIONS=""
parcelport_setup "$PARCELPORT" $((2**POW_START)) $THREADS $PARTITION || exit 1
EXECUTABLE=$1
# HPXFFT_TRANSPOSED_OUT=1: the result stays in the transposed layout (no exchange back to the input layout, one
# all-to-all less); default 0 returns the original layout
TRANSPOSED_ARG=""
if [[ "${HPXFFT_TRANSPOSED_OUT:-0}" == "1" ]]; then TRANSPOSED_ARG="--transposed_out=1"; fi
# weak scaling grows nx with the number of nodes, ny (and nz) stay BASE_SIZE: the work per node is constant
# the 2D agas component needs ny / 2 + 1 divisible by the number of localities: ny = BASE_SIZE - 2
NY_OFFSET=0
if [[ "$(basename "$EXECUTABLE")" == *"agas"* ]]; then
    NY_OFFSET=2
fi
# the size of the first node count is BASE_SIZE times its number of nodes (1 when starting at 2^0)
START_NODES_COUNT=$((2**POW_START))
ARGUMENTS="--nx=$((BASE_SIZE*START_NODES_COUNT)) --ny=$((BASE_SIZE - NY_OFFSET)) --plan=$2 --run=$6"
if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then
    ARGUMENTS="--nx=$((BASE_SIZE*START_NODES_COUNT)) --ny=$BASE_SIZE --nz=$BASE_SIZE --plan=$2 --run=$6"
fi

# Weak scaling loop from 2^pow_start to 2^pow_stop nodes
echo 'Submiting:' $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS
HPX_COMMANDLINE_OPTIONS=$OPTIONS $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS --header=true
for (( j=1; j<$LOOP; j=j+1 ))
do
    echo 'Submiting:' $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS
    HPX_COMMANDLINE_OPTIONS=$OPTIONS $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS
done
for (( i=2**($POW_START+1); i<=2**$POW_STOP; i=i*2 ))
do
    parcelport_setup "$PARCELPORT" $i $THREADS $PARTITION || exit 1
    ARGUMENTS="--nx=$((BASE_SIZE*i)) --ny=$((BASE_SIZE - NY_OFFSET)) --plan=$2 --run=$6"
    if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then
        ARGUMENTS="--nx=$((BASE_SIZE*i)) --ny=$((BASE_SIZE)) --nz=$BASE_SIZE --plan=$2 --run=$6"
    fi
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        echo 'Submiting:' $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS
        HPX_COMMANDLINE_OPTIONS=$OPTIONS $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS
    done
done
# Log Info
date

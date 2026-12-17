#!/bin/bash

# Benchmark script for distributed memory problem size scaling (fixed number of nodes)
# $1: Executable name
# $2: FFTW planning flag (estimate/measure)
# $3: Number of nodes
# $4: Starting size power (the first size is 2^$4)
# $5: Stopping size power
# $6: HPX collective (scatter/all_to_all/scatter_async)
# $7: Number of threads per node
# $8: Number of runs
# $9: Partition
# $10: HPX Parcelport (tcp/mpi/lci/lcw/openshmem/gasnet)
# The pencil example needs a square number of nodes times LOCALITIES_PER_NODE (see run_hpxfft_pencil_strong_distributed.sh)

# Log Info
pwd; hostname; date
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"
# the pencil runs first-touch their memory and do not interleave the pages
if [[ "$(basename "$1")" == *"pencil"* ]]; then numa_setup 0; else numa_setup 1; fi
wisdom_setup "$2"
# Parcelport launcher (tcp/mpi/lci/lcw/openshmem/gasnet)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/parcelport.sh"
# Parameters
NODES=$3
POW_START=$4
POW_STOP=$5
THREADS=$7
LOOP=$8
PARTITION=$9
PARCELPORT=${10}
LPN=${LOCALITIES_PER_NODE:-1}
# Get run command
OPTIONS=""
# the pencil decomposition needs a square number of localities
if [[ "$(basename "$1")" == *"pencil"* ]]; then
    LOCALITIES=$((NODES * LPN))
    ROOT=$(awk -v n="$LOCALITIES" 'BEGIN { print int(sqrt(n) + 0.5) }')
    if (( ROOT * ROOT != LOCALITIES )); then
        echo "Error: the pencil example needs a square number of localities, not $NODES nodes x $LPN = $LOCALITIES." >&2
        exit 1
    fi
fi
parcelport_setup "$PARCELPORT" $NODES $THREADS $PARTITION || exit 1
EXECUTABLE=$1
require_exe "$EXECUTABLE"
TRANSPOSED_ARG=""
if [[ "${HPXFFT_TRANSPOSED_OUT:-0}" == "1" ]]; then TRANSPOSED_ARG="--transposed_out=1"; fi
# the 2D agas component needs ny / 2 + 1 divisible by the number of localities: ny = size - 2
NY_OFFSET=0
if [[ "$(basename "$EXECUTABLE")" == *"agas"* ]]; then NY_OFFSET=2; fi
# MPI parcelport with several localities per node: 2 background progress threads per locality
MPI_ARG=""
if [[ "$PARCELPORT" == "mpi" && "$LPN" -gt 1 ]]; then
    MPI_ARG="--hpx:ini=hpx.parcel.mpi.background_threads=${MPI_BACKGROUND_THREADS:-2}"
fi
HEADER="--header=true"
# Size scaling loop from 2^pow_start to 2^pow_stop
for (( p=POW_START; p<=POW_STOP; p=p+1 ))
do
    SIZE=$((2**p))
    ARGUMENTS="--nx=$SIZE --ny=$((SIZE - NY_OFFSET)) --plan=$2 --run=$6"
    if [[ "$(basename "$EXECUTABLE")" == *"3d"* ]]; then
        ARGUMENTS="--nx=$SIZE --ny=$SIZE --nz=$SIZE --plan=$2 --run=$6"
    fi
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        echo 'Submiting:' $COMMAND $EXECUTABLE $ARGUMENTS $MPI_ARG $TRANSPOSED_ARG $PARCELPORTS
        HPX_COMMANDLINE_OPTIONS=$OPTIONS $COMMAND $EXECUTABLE $ARGUMENTS $MPI_ARG $TRANSPOSED_ARG $PARCELPORTS $HEADER
        HEADER=""
    done
done
# Log Info
date

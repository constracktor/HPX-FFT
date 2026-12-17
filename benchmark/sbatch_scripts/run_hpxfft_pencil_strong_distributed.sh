#!/bin/bash
#SBATCH --error=hpxfft_error_%A.log    # Error Log

# Benchmark script for distributed memory strong scaling for pencil decomposition
# $1: Executable name
# $2: FFTW planning flag (estimate/measure)
# $3: Starting square number of nodes
# $4: Stopping square number of nodes
# $5: Base size
# $6: HPX collective (scatter/all_to_all/scatter_async)
# $7: Number of threads per node
# $8: Number of runs
# $9: Partition
# $10: HPX Parcelport (tcp/mpi/lci/lcw/openshmem/gasnet)

# Log Info
pwd; hostname; date
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"
# The pencil runs do not interleave the memory pages over the NUMA domains (numactl --interleave=all costs about 6% with
# LCI and 16% with MPI at 3072^3 on 9 nodes): the examples touch their memory in parallel. Enable it with NUMA_INTERLEAVE=1.
numa_setup 0
# FFTW wisdom: with measure/patient/exhaustive the first run of a configuration (example, size, threads, ranks) saves
# its wisdom in $WISDOM_DIR and the repeats load it, so every repeat uses the same plans and does not plan again. The
# directory must be on a shared file system for multi-node runs. Disable with WISDOM=0; estimate never uses wisdom.
wisdom_setup "$2"
# Parcelport launcher (tcp/mpi/lci/lcw/openshmem/gasnet)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/parcelport.sh"
# Parameters
NODES_START=$3
NODES_STOP=$4
BASE_SIZE=$5
THREADS=$7
LOOP=$8
PARTITION=$9
PARCELPORT=${10}
# The pencil decomposition needs a square number of localities: nodes x LOCALITIES_PER_NODE (default 1, see parcelport.sh)
# with nodes = i^2 is square for every i if LOCALITIES_PER_NODE is a square (1, 4, 9, ...)
LPN=${LOCALITIES_PER_NODE:-1}
case "$LPN" in 1 | 4 | 9 | 16) ;; *) echo "Error: LOCALITIES_PER_NODE=$LPN is not a square number." >&2; exit 1 ;; esac
# Get run command
OPTIONS=""
parcelport_setup "$PARCELPORT" $((NODES_START**2)) $THREADS $PARTITION || exit 1
EXECUTABLE=$1
require_exe "$EXECUTABLE"
# HPXFFT_TRANSPOSED_OUT=1: the result stays in the transposed layout (no exchange back to the input layout, one
# all-to-all less); default 0 returns the original layout
TRANSPOSED_ARG=""
if [[ "${HPXFFT_TRANSPOSED_OUT:-0}" == "1" ]]; then TRANSPOSED_ARG="--transposed_out=1"; fi
# SCALING=weak: weak scaling, nx = ny = BASE_SIZE x i on i^2 nodes and nz = BASE_SIZE (the work per node stays constant)
SCALING=${SCALING:-strong}
PLAN_FLAG=$2
HPX_COLLECTIVE=$6
# set_arguments i: the arguments for i^2 nodes
set_arguments() {
    local n=$BASE_SIZE nz=$BASE_SIZE PLAN=$PLAN_FLAG COLLECTIVE=$HPX_COLLECTIVE
    if [[ "$SCALING" == "weak" ]]; then n=$((BASE_SIZE * $1)); fi
    ARGUMENTS="--nx=$n --ny=$n --nz=$nz --plan=$PLAN --run=$COLLECTIVE"
    # MPI parcelport with several localities per node: 2 background progress threads per locality instead of the default
    # (-1) are about 18% faster at 3072^3 on 9 nodes with 4x12 (more than 6 get slower). Override with MPI_BACKGROUND_THREADS.
    if [[ "$PARCELPORT" == "mpi" && "$LPN" -gt 1 ]]; then
        ARGUMENTS="$ARGUMENTS --hpx:ini=hpx.parcel.mpi.background_threads=${MPI_BACKGROUND_THREADS:-2}"
    fi
}
# Scaling loop from NODES_START^2 to NODES_STOP^2 nodes
set_arguments $NODES_START
echo 'Submiting:' $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS
HPX_COMMANDLINE_OPTIONS=$OPTIONS $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS --header=true
for (( j=1; j<$LOOP; j=j+1 ))
do
    echo 'Submiting:' $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS
    HPX_COMMANDLINE_OPTIONS=$OPTIONS $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS
done
for (( i=NODES_START+1; i<=NODES_STOP; i=i+1 ))
do
    SIZE=$((i**2))
    parcelport_setup "$PARCELPORT" $SIZE $THREADS $PARTITION || exit 1
    set_arguments $i
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        echo 'Submiting:' $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS
        HPX_COMMANDLINE_OPTIONS=$OPTIONS $COMMAND $EXECUTABLE $ARGUMENTS $TRANSPOSED_ARG $PARCELPORTS
    done
done
# Log Info
date

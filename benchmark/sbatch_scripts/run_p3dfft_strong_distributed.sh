#!/bin/bash
#SBATCH --error=p3dfft_error_%A.log    # Error Log

# Benchmark script for distributed memory strong scaling
# $1: Executable name
# $2: FFTW planning flag (estimate/measure)
# $3: Starting number of nodes
# $4: Stopping number of nodes
# $5: Base size
# $6: Number of threads per node
# $7: Number of runs
# $8: Partition

# Log Info
pwd; hostname; date
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common.sh"
# The pencil runs do not interleave the memory pages over the NUMA domains (numactl --interleave=all costs about 6% with
# LCI and 16% with MPI at 3072^3 on 9 nodes): the examples touch their memory in parallel. Enable it with NUMA_INTERLEAVE=1.
numa_setup 0
# Pin OpenMP threads to cores (inside the CPUs Slurm gives each task)
omp_pin
# Parameters
NODES_START=$3
NODES_STOP=$4
BASE_SIZE=$5
THREADS=$6
LOOP=$7
PARTITION=$8
# Get run command
COMMAND="srun --mpi=pmix -p $PARTITION -N $((NODES_START**2)) -n $((NODES_START**2)) -c $THREADS $NUMA"
EXECUTABLE=$1
require_exe "$EXECUTABLE"
# SCALING=weak: weak scaling, ny = nz = BASE_SIZE x i on i^2 nodes (the process grid splits y and z) and nx = BASE_SIZE
# (contiguous, halved by the r2c transform): the work per node stays constant
SCALING=${SCALING:-strong}
# set_arguments i: the arguments for i^2 nodes
set_arguments() {
    if [[ "$SCALING" == "weak" ]]; then ARGUMENTS="$BASE_SIZE $((BASE_SIZE * $1)) $((BASE_SIZE * $1)) 2"
    else ARGUMENTS="$BASE_SIZE $BASE_SIZE $BASE_SIZE 2"; fi
}
# the runtime file is shared with the P3DFFT++ slab runs (ndim column): write the header only once
HEADER=$(header_for runtimes/runtimes_p3dfft_mpi_omp_3d.txt)
# Scaling loop from NODES_START^2 to NODES_STOP^2 nodes
set_arguments $NODES_START
echo 'Submiting:' $COMMAND $EXECUTABLE $THREADS $ARGUMENTS
$COMMAND $EXECUTABLE $THREADS $ARGUMENTS $HEADER
for (( j=1; j<$LOOP; j=j+1 ))
do
    echo 'Submiting:' $COMMAND $EXECUTABLE $THREADS $ARGUMENTS
    $COMMAND $EXECUTABLE $THREADS $ARGUMENTS 0
done
for (( i=NODES_START+1; i<=NODES_STOP; i=i+1 ))
do
    SIZE=$((i**2))
    set_arguments $i
    COMMAND="srun --mpi=pmix -p $PARTITION -N $SIZE -n $SIZE -c $THREADS $NUMA"
    for (( j=0; j<$LOOP; j=j+1 ))
    do
        echo 'Submiting:' $COMMAND $EXECUTABLE $THREADS $ARGUMENTS
        $COMMAND $EXECUTABLE $THREADS $ARGUMENTS 0
    done
done
# Log Info
date

#!/bin/bash

# Benchmark script for the distributed GPU FFT (one GPU per locality): strong or weak scaling over the number of GPUs
# $1: Executable name (hpxfft_distributed_loop_gpu_2d)
# $2: Scaling (strong/weak)
# $3: Exchange of the GPUs (p2p/all_to_all)
# $4: Transport: mpi_device (CUDA-aware MPI parcelport, device memory), mpi_staged (MPI parcelport, HPX stages the
#     device data through pinned host memory), tcp, ucx or nccl (device conduits)
# $5: Smallest number of GPUs (exponent: 2^n)
# $6: Largest number of GPUs (exponent: 2^n)
# $7: Base size (strong: nx = ny = size, weak: size for one GPU, nx = size * GPUs)
# $8: Number of runs
# $9: Partition
# $10: GPUs per node
# $11: Number of CPU threads per locality (default 8)

pwd; hostname; date
SCALING=$2
FLAG=$3
TRANSPORT=$4
POW_START=$5
POW_STOP=$6
BASE_SIZE=$7
LOOP=$8
PARTITION=$9
GPUS_PER_NODE=${10}
THREADS=${11:-8}
EXECUTABLE=$1
case $TRANSPORT in
    mpi_device) NETWORK="--hpx:ini=hpx.parcel.mpi.enable=1 --hpx:ini=hpx.parcel.tcp.enable=0 --hpx:ini=hpx.parcel.mpi.device_memory=1" ;;
    mpi_staged) NETWORK="--hpx:ini=hpx.parcel.mpi.enable=1 --hpx:ini=hpx.parcel.tcp.enable=0 --hpx:ini=hpx.parcel.mpi.device_memory=0" ;;
    tcp) NETWORK="--hpx:ini=hpx.parcel.mpi.enable=0 --hpx:ini=hpx.parcel.tcp.enable=1" ;;
    ucx | nccl) NETWORK="--hpx:ini=hpx.parcel.mpi.enable=1 --hpx:ini=hpx.parcel.tcp.enable=0 --hpx:ini=hpx.parcel.device_conduit=$TRANSPORT" ;;
    *) echo "Unknown transport $TRANSPORT"; exit 1 ;;
esac
FIRST=true
for (( i=2**POW_START; i<=2**POW_STOP; i=i*2 ))
do
    NODES=$(( (i + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))
    PER_NODE=$(( i < GPUS_PER_NODE ? i : GPUS_PER_NODE ))
    COMMAND="srun --mpi=pmix -p $PARTITION -N $NODES --ntasks-per-node=$PER_NODE -c $THREADS --gpus-per-task=1 --gpu-bind=single:1"
    if [ "$SCALING" == "weak" ]; then
        NX=$((BASE_SIZE * i))
    else
        NX=$BASE_SIZE
    fi
    ARGUMENTS="--nx=$NX --ny=$BASE_SIZE --run=$FLAG"
    for (( j=0; j<LOOP; j++ ))
    do
        echo 'Submiting:' $COMMAND $EXECUTABLE $ARGUMENTS $NETWORK
        $COMMAND $EXECUTABLE $ARGUMENTS $NETWORK --header=$FIRST
        FIRST=false
    done
done
date

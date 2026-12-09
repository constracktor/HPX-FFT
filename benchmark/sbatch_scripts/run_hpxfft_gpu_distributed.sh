#!/bin/bash

# Benchmark script for the distributed GPU FFT (one GPU per locality): strong or weak scaling over the number of GPUs
# $1: Executable name (hpxfft_distributed_loop_gpu_2d)
# $2: Scaling (strong/weak)
# $3: Exchange of the GPUs (mailbox/p2p/all_to_all)
# $4: Transport: mpi_device (CUDA-aware MPI parcelport, device memory), mpi_staged (MPI parcelport, HPX stages the
#     device data through pinned host memory), tcp, ucx or nccl (device conduits)
# $5: Smallest number of GPUs (exponent: 2^n)
# $6: Largest number of GPUs (exponent: 2^n)
# $7: Base size (strong: nx = ny = size, weak: size for one GPU, nx = size * GPUs)
# $8: Number of runs
# $9: Partition
# $10: GPUs per node
# $11: Number of CPU threads per locality (default 8)
# Environment: LAUNCHER=local starts the localities as plain processes of this node (TCP parcelport, one GPU each through
# CUDA_VISIBLE_DEVICES, at most GPUS_PER_NODE localities, no srun inside): for machines where srun --mpi=pmix does not
# work (anvil: the PMIx of the spack Open MPI misses its munge plugin). Run it inside an allocation of that node. It
# needs transport tcp: any other one is an error.
# The transport is recorded in the runtime file (column transport, --transport_label). EXTRA_ARGUMENTS: further
# arguments of the program (e.g. --nz for the 3D examples). SQUARE_LOCALITIES_ONLY=1: skip the numbers of GPUs that are
# not square (the pencil decomposition).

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
if [ "${LAUNCHER:-srun}" == "local" ] && [ "$TRANSPORT" != "tcp" ]; then
    echo "LAUNCHER=local runs the TCP parcelport only: transport $TRANSPORT is not possible, use tcp"
    exit 1
fi
# one run of the program on $1 localities with the arguments $2
run_once() {
    local localities=$1 arguments=$2 header=$3
    if [ "${LAUNCHER:-srun}" == "local" ]; then
        local pids=() i extra
        for (( i=0; i<localities; i++ ))
        do
            extra=""
            [ $localities -gt 1 ] && extra="--hpx:localities=$localities --hpx:node=$i"
            CUDA_VISIBLE_DEVICES=$i $EXECUTABLE $arguments $extra --hpx:threads=$THREADS --hpx:ignore-batch-env \
                --hpx:ini=hpx.parcel.mpi.enable=0 --hpx:ini=hpx.parcel.tcp.enable=1 --header=$header &
            pids+=($!)
        done
        wait "${pids[@]}"
        return
    fi
    local nodes=$(( (localities + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))
    local per_node=$(( localities < GPUS_PER_NODE ? localities : GPUS_PER_NODE ))
    srun --mpi=pmix -p $PARTITION -N $nodes --ntasks-per-node=$per_node -c $THREADS --gpus-per-task=1 --gpu-bind=single:1 \
        $EXECUTABLE $arguments $NETWORK --header=$header
}
FIRST=true
for (( i=2**POW_START; i<=2**POW_STOP; i=i*2 ))
do
    if [ "$SCALING" == "weak" ]; then
        NX=$((BASE_SIZE * i))
    else
        NX=$BASE_SIZE
    fi
    if [ "${SQUARE_LOCALITIES_ONLY:-0}" == "1" ]; then
        q=1
        while (( (q + 1) * (q + 1) <= i )); do q=$((q + 1)); done
        if (( q * q != i )); then
            echo "Skipping $i localities: not a square number"
            continue
        fi
    fi
    ARGUMENTS="--nx=$NX --ny=$BASE_SIZE ${EXTRA_ARGUMENTS:-} --run=$FLAG --transport_label=$TRANSPORT"
    for (( j=0; j<LOOP; j++ ))
    do
        echo "Running: $i localities, $EXECUTABLE $ARGUMENTS ($TRANSPORT)"
        run_once $i "$ARGUMENTS" $FIRST
        FIRST=false
    done
done
date

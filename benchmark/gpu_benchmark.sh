#!/usr/bin/bash
# Benchmark script for the GPU (cuFFT) variants. Runs one benchmark after the other in the foreground (each step is an
# srun from this shell): start it in tmux/screen or with nohup.
# $1: shared | strong | weak
# $2: Exchange of the GPUs for strong/weak (mailbox/p2p/all_to_all)
# $3: Transport for strong/weak (mpi_device/mpi_staged/tcp/ucx/nccl; LAUNCHER=local: tcp only)
# --device_resident (after $3): the device-resident example (hpxfft_distributed_loop_gpu_2d_device, ..._3d_slab_device,
# ..._3d_pencil_device: data in a device buffer, no host copies) instead of the host API; results in
# <scaling>/<exchange>_<transport>_device/
# Results of strong/weak go to gpu_benchmark_on_$PARTITION/<scaling>/<exchange>_<transport>/ (DIM=slab or pencil:
# <scaling>_3d_<DIM>/...)
# Environment: PARTITION (default DGX-A100), GPUS_PER_NODE (default 4), BASE_POW (strong: size 2^BASE_POW, default 14;
# 9 for 3D), GPU_POW (largest number of GPUs 2^n, default 2), EXAMPLES_BUILD (build directory of the GPU examples), DIM
# (2d, default, or slab / pencil for the distributed 3D classes on 2^BASE_POW cubes; the pencil runs only on square
# numbers of GPUs, the other counts end with a message)
################################################################################
# Config
################################################################################
TOP_DIR=$(pwd)
EXAMPLES_BUILD=${EXAMPLES_BUILD:-$TOP_DIR/examples/hpxfft/build_gpu}
PARTITION=${PARTITION:-DGX-A100}
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
DIM=${DIM:-2d}
if [ "$DIM" == "2d" ]; then
    BASE_POW=${BASE_POW:-14}
    PROGRAM=hpxfft_distributed_loop_gpu_2d
    SCALING_SUFFIX=""
else
    BASE_POW=${BASE_POW:-9}
    PROGRAM=hpxfft_distributed_loop_gpu_3d_$DIM
    SCALING_SUFFIX="_3d_$DIM"
    # nz of the cube (the run script sets nx and ny)
    export EXTRA_ARGUMENTS="--nz=$((2**BASE_POW))"
fi
GPU_POW=${GPU_POW:-2}
LOOP=${LOOP:-10}
SCALING=$1
DEVICE_SUFFIX=""
if [ "$4" == "--device_resident" ]; then
    DEVICE_SUFFIX="_device"
fi
if [ -z "$SCALING" ]; then
    echo "Usage: gpu_benchmark.sh shared | strong/weak mailbox/p2p/all_to_all mpi_device/mpi_staged/tcp/ucx/nccl"
    exit 1
fi
SCRIPT_DIR=$TOP_DIR/benchmark/sbatch_scripts
RESULT_DIR=$TOP_DIR/gpu_benchmark_on_$PARTITION
if [ "$SCALING" == "shared" ]; then
    mkdir -p $RESULT_DIR/$SCALING
    cd $RESULT_DIR/$SCALING || exit 1
    # size scaling on one GPU from 2^8 to 2^15
    $SCRIPT_DIR/run_hpxfft_gpu_shared.sh $EXAMPLES_BUILD/hpxfft_shared_loop_gpu_2d 8 15 $LOOP $PARTITION
else
    FLAG=${2:?exchange mailbox/p2p/all_to_all}
    TRANSPORT=${3:?transport mpi_device/mpi_staged/tcp/ucx/nccl}
    if [ "${LAUNCHER:-srun}" == "local" ] && [ "$TRANSPORT" != "tcp" ]; then
        echo "LAUNCHER=local runs the TCP parcelport only: transport $TRANSPORT is not possible, use tcp"
        exit 1
    fi
    # one directory per exchange and transport: <scaling>/<exchange>_<transport>
    mkdir -p $RESULT_DIR/$SCALING$SCALING_SUFFIX/${FLAG}_$TRANSPORT$DEVICE_SUFFIX
    cd $RESULT_DIR/$SCALING$SCALING_SUFFIX/${FLAG}_$TRANSPORT$DEVICE_SUFFIX || exit 1
    # strong scaling (fixed size) or weak scaling (size per GPU fixed) from 1 to 2^GPU_POW GPUs
    $SCRIPT_DIR/run_hpxfft_gpu_distributed.sh $EXAMPLES_BUILD/$PROGRAM$DEVICE_SUFFIX $SCALING $FLAG $TRANSPORT \
        0 $GPU_POW $((2**BASE_POW)) $LOOP $PARTITION $GPUS_PER_NODE
fi

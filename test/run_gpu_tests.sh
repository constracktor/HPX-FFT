#!/bin/bash
# GPU tests on one GPU of a GPU node, e.g.
#   sbatch -p DGX-A100 -N1 -n1 -c 8 --gres=gpu:1 --time=00:10:00 test/run_gpu_tests.sh <build dir of the tests>
# Environment: LD_LIBRARY_PATH must contain the HPX, CUDA and compiler runtime libraries (as for the build).
cd "${1:?build directory of the tests}" || exit 1
nvidia-smi -L
ctest -L gpu --output-on-failure

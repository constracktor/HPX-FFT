#!/usr/bin/bash
#SBATCH --output=output_compile_gpu_%j.log
#SBATCH --error=output_error_compile_gpu_%j.log
# Builds and installs the core library with the cuFFT backend (HPXFFT_WITH_CUDA=ON) into ./install_gpu.
# Needs an HPX master built with CUDA and Thrust. Environment (all optional):
#   HPX_DIR            directory of HPXConfig.cmake of that HPX (default: found through CMAKE_PREFIX_PATH)
#   CUDA_HOME          CUDA toolkit >= 12.4 (default: /usr/local/cuda)
#   CUDA_ARCHITECTURES e.g. 80 for A100 (default 80)
#   CUDA_HOST_COMPILER host compiler of nvcc (default: the C++ compiler of CMake)
#   BUILD_DIR, INSTALL_DIR  default build_gpu and ./install_gpu
#   CMAKE_EXTRA_ARGS   more arguments for cmake, e.g. -DMPI_CXX_LIB_NAMES=mpi to find a particular MPI
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}" || exit 1
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH
BUILD_DIR=${BUILD_DIR:-build_gpu}
INSTALL_DIR=${INSTALL_DIR:-$(pwd)/install_gpu}
rm -rf $INSTALL_DIR
rm -rf $BUILD_DIR && mkdir $BUILD_DIR && cd $BUILD_DIR || exit 1
cmake .. -Wno-dev -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$INSTALL_DIR \
    -DHPXFFT_WITH_CUDA=ON -DHPXFFT_ENABLE_FORMAT_TARGETS=OFF \
    -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES:-80} \
    ${HPX_DIR:+-DHPX_DIR=$HPX_DIR} \
    ${CUDA_HOST_COMPILER:+-DCMAKE_CUDA_HOST_COMPILER=$CUDA_HOST_COMPILER} ${CMAKE_EXTRA_ARGS} || exit 1
make -j || exit 1
make install

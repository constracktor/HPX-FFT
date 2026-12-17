#!/usr/bin/bash
#SBATCH --output=output_compile_tests_%j.log      # Standard output log
#SBATCH --error=output_error_compile_tests_%j.log        # Error log file
# run from the repository root, also when started from another directory (sbatch: the submit directory)
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}" || exit 1
################################################################################
# Config
################################################################################
if [[ -n "${HPX_ALL_PARCELPORTS_ROOT:-}" ]]; then
    # HPX with the TCP, MPI, LCI, OpenSHMEM and GASNet parcelports and its dependencies (source its env.sh first)
    echo "Using HPX and the dependencies from ${HPX_ALL_PARCELPORTS_ROOT}"
    module load gcc/14.2.0
elif command -v spack &> /dev/null; then
    echo "Spack command found, checking for environments..."

    # Get current hostname
    HOSTNAME=$(hostname -s)

    if [[ "$HOSTNAME" == buran0[0-9] || "$HOSTNAME" == buran1[0-5] ]]; then
	module load gcc/14.2.0
	LIB_DIR=lib64
	# Check if the spack environment exists
	HPXFFT_SPACK_ENV=hpxfft_x86_buran
	if [[ -z "${SPACK_ENV:-}" ]] && spack env list | grep -q "${HPXFFT_SPACK_ENV}"; then
	    echo "Found ${HPXFFT_SPACK_ENV} environment, activating it."
	    spack env activate ${HPXFFT_SPACK_ENV}
	fi
    elif [[ "$HOSTNAME" == nasrin[0-9]* ]]; then
	module load gcc/14.2.0
	LIB_DIR=lib64
	# Check if the spack environment exists
	HPXFFT_SPACK_ENV=hpxfft_x86_nasrin
	if [[ -z "${SPACK_ENV:-}" ]] && spack env list | grep -q "${HPXFFT_SPACK_ENV}"; then
	    echo "Found ${HPXFFT_SPACK_ENV} environment, activating it."
	    spack env activate ${HPXFFT_SPACK_ENV}
	fi
    else
	echo "Hostname is $HOSTNAME — no action taken."
    fi
else
    echo "Spack command not found. Building example without Spack."
    # Assuming that Spack is not required on given system
fi

################################################################################
# Compilation
################################################################################
# compile.sh installs the library to install/; GNUInstallDirs picks lib or lib64 depending on the host
INSTALL_DIR=$(pwd)/install
if [[ -z "$LIB_DIR" ]]; then
    HPXFFT_DIR=$(dirname "$(find "$INSTALL_DIR" -name HPXFFTConfig.cmake -print -quit)")
else
    HPXFFT_DIR=$INSTALL_DIR/$LIB_DIR/cmake/HPXFFT
fi
cd test
BUILD_DIR=build
CMAKE_COMMAND=cmake
rm -rf $BUILD_DIR && mkdir $BUILD_DIR &&
cd $BUILD_DIR
$CMAKE_COMMAND .. -DCMAKE_BUILD_TYPE=Release -DHPXFFT_DIR=$HPXFFT_DIR
make -j

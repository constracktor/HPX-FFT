# Sourced by the HPX-FFT benchmark scripts. parcelport_setup <parcelport> <nodes> <threads> <partition> sets
#   COMMAND      the launcher (LOCALITIES_PER_NODE localities per node, default 1; $NUMA is added by the caller's script)
#   PARCELPORTS  the HPX options that make <parcelport> the only one (and the bootstrap of the job)
# Parcelports: tcp, mpi, lci (any HPX), lcw, openshmem, gasnet (HPX master 2.1 or newer: PR 7519 and 7655; build it with
# spack install hpxfft.hpx@master networking=tcp,mpi,lci,lcw,openshmem,gasnet; source the env.sh of that stack first so
# that mpirun/oshrun and the libraries are found).
#   tcp, mpi, lci, lcw: srun with PMIx, as before.
#   openshmem:     oshrun (Open MPI with OSHMEM over UCX); the symmetric heap is SMA_SYMMETRIC_SIZE (default 1G).
#                  Do not add --mca sshmem_base_start_address 0: SHMEM initialization fails with it.
#   gasnet:        mpirun with the GASNet-EX ibv conduit (one conduit per HPX build) and the MPI spawner;
#                  GASNET_PHYSMEM_MAX (default 167 GB) skips the 30 s probe of the pinnable memory at start-up.
# Both run inside their own allocation (launch_in_allocation.sh: an sbatch --wait job per run, started from the login
# node like the srun steps), where Open MPI finds the Slurm nodes; HPX must not read the batch environment then
# (--hpx:ignore-batch-env). With HPXFFT_IN_ALLOCATION=1 (a script started with sbatch) they run in that allocation.
PARCELPORT_LIST="tcp/mpi/lci/lcw/openshmem/gasnet"
PARCELPORT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

parcelport_check() {
    case "$1" in
        tcp | mpi | lci | lcw | openshmem | gasnet) return 0 ;;
    esac
    echo "Error: unknown parcelport '$1' (use $PARCELPORT_LIST)." >&2
    return 1
}

parcelport_setup() {
    local pp=$1 nodes=$2 threads=$3 partition=$4 p
    parcelport_check "$pp" || return 1
    case "$pp" in
        tcp | mpi | lci | lcw)
            # LOCALITIES_PER_NODE (default 1): localities per node, each with threads / LOCALITIES_PER_NODE threads
            local lpn=${LOCALITIES_PER_NODE:-1}
            if ((lpn < 1 || threads % lpn != 0)); then
                echo "Error: LOCALITIES_PER_NODE=$lpn must divide the $threads threads per node." >&2
                return 1
            fi
            if ((lpn == 1)); then
                COMMAND="srun --mpi=pmix -p $partition -N $nodes -n $nodes -c $threads $NUMA"
            else
                COMMAND="srun --mpi=pmix -p $partition -N $nodes -n $((nodes * lpn)) --ntasks-per-node=$lpn -c $((threads / lpn)) --cpu-bind=cores $NUMA"
            fi
            # the priority makes it the default parcelport: HPX master (2.1) exits at start-up with lci as the only parcelport without it
            PARCELPORTS="--hpx:ini=hpx.parcel.mpi.enable=0 --hpx:ini=hpx.parcel.tcp.enable=0 --hpx:ini=hpx.parcel.lci.enable=0 --hpx:ini=hpx.parcel.$pp.enable=1 --hpx:ini=hpx.parcel.$pp.priority=1000"
            # the LCW parcelport is only present in HPX builds with HPX_WITH_PARCELPORT_LCW; "!=" accepts a missing key
            if [[ "$pp" == "lcw" ]]; then
                PARCELPORTS="$PARCELPORTS --hpx:ini=hpx.parcel.bootstrap=lcw"
            else
                PARCELPORTS="$PARCELPORTS --hpx:ini=hpx.parcel.lcw.enable!=0"
            fi
            ;;
        openshmem | gasnet)
            if [[ "${LOCALITIES_PER_NODE:-1}" != "1" ]]; then
                echo "Error: LOCALITIES_PER_NODE is only supported by tcp, mpi, lci and lcw." >&2
                return 1
            fi
            local alloc="$PARCELPORT_DIR/launch_in_allocation.sh -p $partition -N $nodes -c $threads --"
            # HPXFFT_IN_ALLOCATION=1: the caller already runs inside an allocation of at least $nodes nodes (sbatch job)
            [[ "${HPXFFT_IN_ALLOCATION:-0}" == "1" ]] && alloc=""
            local map="-n $nodes --map-by ppr:1:node --bind-to none"
            if [[ "$pp" == "openshmem" ]]; then
                COMMAND="$alloc oshrun $map --mca osc ucx -x SMA_SYMMETRIC_SIZE=${SMA_SYMMETRIC_SIZE:-1G} -x LD_LIBRARY_PATH $NUMA"
            else
                export GASNET_QUIET=yes GASNET_IBV_SPAWNER=mpi
                export GASNET_PHYSMEM_MAX="${GASNET_PHYSMEM_MAX:-167 GB}"
                COMMAND="$alloc mpirun $map -x GASNET_QUIET -x GASNET_IBV_SPAWNER -x GASNET_PHYSMEM_MAX -x LD_LIBRARY_PATH $NUMA"
            fi
            PARCELPORTS=""
            for p in tcp mpi lci lcw openshmem gasnet; do
                if [[ "$p" == "$pp" ]]; then
                    PARCELPORTS="$PARCELPORTS --hpx:ini=hpx.parcel.$p.enable=1 --hpx:ini=hpx.parcel.$p.priority=1000"
                else
                    PARCELPORTS="$PARCELPORTS --hpx:ini=hpx.parcel.$p.enable!=0"
                fi
            done
            PARCELPORTS="$PARCELPORTS --hpx:ini=hpx.parcel.bootstrap=$pp --hpx:ini=hpx.max_idle_loop_count=0 --hpx:threads=$threads --hpx:ignore-batch-env"
            ;;
    esac
}

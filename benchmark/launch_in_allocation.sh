#!/bin/bash
# Runs a command (e.g. mpirun or oshrun) inside a fresh Slurm allocation and waits for it, so that a benchmark script
# started on the login node can use launchers that must run on the allocated nodes. Output and exit code are passed on.
# Usage: launch_in_allocation.sh -p <partition> -N <nodes> -c <cpus per node> -- <command> [arguments...]
# DRY_RUN=1: print the command and start nothing
if [[ "${DRY_RUN:-0}" == "1" ]]; then echo "DRY sbatch $*"; exit 0; fi
PARTITION=""; NODES=""; CPUS=""
while getopts "p:N:c:" opt; do
    case $opt in
        p) PARTITION=$OPTARG ;;
        N) NODES=$OPTARG ;;
        c) CPUS=$OPTARG ;;
        *) exit 2 ;;
    esac
done
shift $((OPTIND - 1))
if [[ -z "$PARTITION" || -z "$NODES" || -z "$CPUS" || $# -eq 0 ]]; then
    echo "Usage: launch_in_allocation.sh -p <partition> -N <nodes> -c <cpus> -- <command> [arguments...]" >&2
    exit 2
fi
# the log must be on a shared file system (the compute nodes do not see /tmp of the login node)
LOG=$(mktemp "${LAUNCH_LOG_DIR:-$PWD}/.launch_in_allocation.XXXXXX")
trap 'rm -f "$LOG"' EXIT
# the allocation starts in the directory of the caller and sees its environment (--export=ALL is the default)
# --wait returns the exit code of the batch script, which is the exit code of the command
sbatch --wait -p "$PARTITION" -N "$NODES" --ntasks-per-node=1 -c "$CPUS" --output="$LOG" --error="$LOG" \
    --wrap="cd $(printf '%q' "$PWD") && $(printf '%q ' "$@")" > /dev/null
RC=$?
cat "$LOG"
exit $RC

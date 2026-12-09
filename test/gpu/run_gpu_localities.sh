#!/bin/bash
# Like test/distributed/localities/run_localities.sh, for the GPU tests: every locality sees exactly one GPU
# (CUDA_VISIBLE_DEVICES = locality modulo the number of GPUs of the node; HPX allocates the received device rows on the
# GPU that is current on its threads, so a locality must not see several). Exits with 4 (ctest: skipped) if the machine
# has no CUDA device. If CUDA_VISIBLE_DEVICES is already set (e.g. by Slurm to the GPUs of the job), locality i gets the
# (i modulo count)-th entry of that list instead, so that only the GPUs allocated to the job are used. With
# HPXFFT_TEST_ALL_GPUS=1 every locality sees all GPUs it was given (the classes must then keep their device current on
# every worker thread they run on). A program that cannot run its case on this machine exits with 4; if every
# locality does, so does this script (ctest: skipped). Usage: run_gpu_localities.sh <localities> <exe> [args...]
ngpu=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')
if [ "$ngpu" -eq 0 ]; then
    echo "no CUDA device"
    exit 4
fi
devices=()
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=',' read -r -a devices <<<"$CUDA_VISIBLE_DEVICES"
fi
if [ "${#devices[@]}" -eq 0 ]; then
    for ((d = 0; d < ngpu; d++)); do
        devices+=("$d")
    done
fi
n=$1; exe=$2; shift 2
out=$(mktemp)
trap 'rm -f "$out"' EXIT
pids=()
for ((i = 0; i < n; i++)); do
    if [ "$n" -eq 1 ]; then
        extra=""
    else
        extra="--hpx:localities=$n --hpx:node=$i"
    fi
    if [ "${HPXFFT_TEST_ALL_GPUS:-0}" = 1 ]; then
        visible=()
    else
        visible=("CUDA_VISIBLE_DEVICES=${devices[i % ${#devices[@]}]}")
    fi
    env "${visible[@]}" timeout -k 5 180 "$exe" "$@" $extra --hpx:threads=2 --hpx:ignore-batch-env >>"$out" 2>&1 &
    pids+=($!)
done
rc=0
skipped=0
for pid in "${pids[@]}"; do
    wait "$pid"
    case $? in
        0) ;;
        4) skipped=$((skipped + 1)) ;;
        *) rc=1 ;;
    esac
done
cat "$out"
# a locality that cannot run its case exits with 4: the case is skipped if every locality skipped it
if [ "$skipped" -eq "$n" ]; then
    echo "run_gpu_localities: skipped on every locality"
    exit 4
fi
if [ "$skipped" -ne 0 ]; then
    echo "run_gpu_localities: skipped on $skipped of $n localities only"
    rc=1
fi
passes=$(grep -c '^PASS' "$out")
if [ "$passes" -ne "$n" ]; then
    echo "run_gpu_localities: expected $n PASS lines, found $passes"
    rc=1
fi
exit $rc

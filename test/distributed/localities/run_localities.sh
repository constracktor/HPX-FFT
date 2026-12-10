#!/bin/bash
# Run a test executable on N localities of this machine (like hpxrun.py -l N): run_localities.sh <localities> <exe> [args...]
# Uses the default HPX ports; CMake serializes these tests with a resource lock. Fails if any locality fails, if the
# number of PASS lines differs from the number of localities, or if the run takes longer than 180 s. A locality that
# fails is reported with its exit code, one that hits the timeout as still running, and both with whether they printed
# their PASS line first.
n=$1; exe=$2; shift 2
out=$(mktemp)
trap 'rm -f "$out"' EXIT
pids=()
if [ "$n" -eq 1 ]; then
    timeout -k 5 180 "$exe" "$@" --hpx:threads=2 --hpx:ignore-batch-env >>"$out" 2>&1 &
    pids+=($!)
else
    for ((i = 0; i < n; i++)); do
        timeout -k 5 180 "$exe" "$@" --hpx:localities=$n --hpx:node=$i --hpx:threads=2 --hpx:ignore-batch-env >>"$out" 2>&1 &
        pids+=($!)
    done
fi
rc=0
status=()
for pid in "${pids[@]}"; do
    wait "$pid"
    status+=($?)
done
cat "$out"
for i in "${!status[@]}"; do
    if [ "${status[$i]}" -ne 0 ]; then
        rc=1
        reason="exit code ${status[$i]}"
        # timeout: 124 (SIGTERM), 137 (killed after 5 s more)
        if [ "${status[$i]}" -eq 124 ] || [ "${status[$i]}" -eq 137 ]; then
            reason="still running after 180 s"
        fi
        passed="without"
        if grep -qE "^PASS locality $i( |$)" "$out"; then
            passed="after"
        fi
        echo "run_localities: locality $i: $reason, $passed its PASS line"
    fi
done
passes=$(grep -c '^PASS' "$out")
if [ "$passes" -ne "$n" ]; then
    echo "run_localities: expected $n PASS lines, found $passes"
    rc=1
fi
exit $rc

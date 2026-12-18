#!/usr/bin/env bash
# Thin-output-side sweep for tcontract-rs#160: short side {1,2,4,6,8,12,16,24,32}
# in both orientations at K=141, long=282, plus controls, all four dtypes, 1T
# and 4T, `absent` (overwrite) mode only. Three sessions, each sub-run guarded
# by the measured checkout's pinned.sh and idle_cpus.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
sessions=${1:-3}
start=${2:-1}
prefix=thin-session
idle=$root/benchmarks/scripts/idle_cpus.py
pinned=$root/benchmarks/scripts/pinned.sh
target=${CARGO_TARGET_DIR:-$root/target}
bin=$target/release/faer-limit-sweep
out=$here/results
mkdir -p "$out"

CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-4} CARGO_TARGET_DIR=$target \
    cargo build --release --manifest-path "$here/Cargo.toml" >&2

run_pinned() {
    local s=$1 t=$2 attempt cpu
    for attempt in 1 2 3 4 5; do
        if ! cpu=$(python3 "$idle" pick "$t" --seconds 3 2>/dev/null); then
            echo "run-thin.sh: no idle ${t}-CPU set; waiting" >&2
            sleep 30
            continue
        fi
        echo "run-thin.sh: session $s, ${t}T on cpus $cpu" >&2
        if bash "$pinned" "$cpu" -- "$bin" --shapes thin --c-modes absent \
            --threads "$t" --arms default,packed,faer_forced \
            --reps 5 --prime-ms 500 --csv "$out/.tmp.$s.$t.csv" \
            > "$out/.tmp.$s.$t.txt" 2> "$out/.tmp.$s.$t.guard" \
            && grep -q "idle before and after" "$out/.tmp.$s.$t.guard"; then
            {
                echo "=== session $s, ${t}T, cpus=$cpu ==="
                cat "$out/.tmp.$s.$t.guard"
            } >> "$out/$prefix$s.guard"
            cat "$out/.tmp.$s.$t.txt" >> "$out/$prefix$s.txt"
            if [ -s "$out/$prefix$s.csv" ]; then
                tail -n +2 "$out/.tmp.$s.$t.csv" >> "$out/$prefix$s.csv"
            else
                cat "$out/.tmp.$s.$t.csv" >> "$out/$prefix$s.csv"
            fi
            rm -f "$out/.tmp.$s.$t.csv" "$out/.tmp.$s.$t.txt" "$out/.tmp.$s.$t.guard"
            return 0
        fi
        echo "run-thin.sh: session $s ${t}T discarded (no idle guard); retrying" >&2
        rm -f "$out/.tmp.$s.$t.csv" "$out/.tmp.$s.$t.txt" "$out/.tmp.$s.$t.guard"
        sleep 5
    done
    echo "run-thin.sh: session $s ${t}T produced no valid guarded run" >&2
    return 1
}

for s in $(seq "$start" $((start + sessions - 1))); do
    : > "$out/$prefix$s.csv"
    : > "$out/$prefix$s.txt"
    : > "$out/$prefix$s.guard"
    run_pinned "$s" 1
    run_pinned "$s" 4
done
echo "run-thin.sh: wrote $out/${prefix}*.{csv,txt,guard}" >&2

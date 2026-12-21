#!/usr/bin/env bash
# boundary-protocol: b1
# Run one measurement pinned to CPUS, valid only if CPUS were idle right
# before and right after it (PERFORMANCE_TIPS.md, Performance-Sensitive Tests
# And Benchmarks). The command's stdout is printed only for a valid run; a run
# spoiled by other load is retried up to PINNED_RETRIES times (default 3),
# waiting PINNED_WAIT seconds (default 30) for the cores to become idle.
#
#   pinned.sh CPUS -- COMMAND [ARGS...]
#
# Exits 75 when no valid run was obtained. CPU affinity is Linux-only: on
# other hosts the command runs unpinned and a note goes to stderr.
# With PINNED_BOUNDARY_FD, b1 start/stop/accept/discard markers require an ok
# acknowledgement; protocol failure (or unavailable pinning) exits 74. No
# unpinned fallback is allowed in b1, and a measured command's nonzero status
# is preserved after its stop/discard markers.
#
# Effective guard-policy reporting adapted back from `tensor4all/tlinalg-rs`
# `benchmarks/scripts/pinned.sh` at 37d7195d, itself adapted from this
# repository (MIT, Copyright (c) 2026 Lukas Devos and tensor4all
# contributors). The policy variables, the echoed window/threshold/budget and
# the retained idle_cpus.py report are that version's, so the guard log records
# the policy that was actually in force -- including the SMT siblings checked --
# rather than the one a reader would have to assume.
# Boundary protocol b1 is ported from `tensor4all/campaign-toolkit`
# `benchmarks/scripts/pinned.sh` at a6bdb989082d46cb2524d4571279837a33fa26ee;
# see its docs/migrating-a-campaign.md, "Frequency boundary protocol b1".
set -euo pipefail
cpus=$1; shift
[[ ${1:-} == -- ]] && shift
here=$(cd "$(dirname "$0")" && pwd)
seconds=${PINNED_IDLE_SECONDS:-3}
max_busy=${PINNED_MAX_BUSY:-0.05}
retries=${PINNED_RETRIES:-3}
wait=${PINNED_WAIT:-30}
check() (
    if [[ -n ${PINNED_BOUNDARY_FD:-} ]]; then
        exec {PINNED_BOUNDARY_FD}>&-
        unset PINNED_BOUNDARY_FD
    fi
    python3 "$here/idle_cpus.py" check "$cpus" --seconds "$seconds" --max-busy "$max_busy"
)
# The recorder owns sampling; this script owns the measurement/retry boundaries.
boundary() {
    [[ -n ${PINNED_BOUNDARY_FD:-} ]] || return 0
    local reply
    if ! printf '%s\n' "$1" >&"$PINNED_BOUNDARY_FD" ||
        ! IFS= read -r -t 30 -u "$PINNED_BOUNDARY_FD" reply ||
        [[ $reply != ok ]]; then
        echo "pinned.sh: boundary protocol b1 acknowledgement failed" >&2
        exit 74
    fi
}
if [[ $(uname -s) != Linux ]] || [[ ! -r /proc/stat ]] || ! command -v taskset >/dev/null; then
    if [[ -n ${PINNED_BOUNDARY_FD:-} ]]; then
        echo "pinned.sh: boundary protocol b1 requires CPU pinning; nothing measured" >&2
        exit 74
    fi
    echo "pinned.sh: CPU pinning unavailable on this host (Linux only); running unpinned" >&2
    exec "$@"
fi
echo "pinned.sh: cpus=$cpus idle_window=${seconds}s max_busy=$max_busy retries=$retries" >&2
tmp=$(mktemp); trap 'rm -f "$tmp"' EXIT
for attempt in $(seq 1 "$retries"); do
    if ! check; then
        echo "pinned.sh: cpus $cpus busy before run (attempt $attempt); waiting" >&2
        sleep "$wait"; continue
    fi
    boundary start
    status=0
    # Never expose the guard channel to the measured command.
    if (
        if [[ -n ${PINNED_BOUNDARY_FD:-} ]]; then
            exec {PINNED_BOUNDARY_FD}>&-
            unset PINNED_BOUNDARY_FD
        fi
        exec taskset -c "$cpus" "$@"
    ) > "$tmp"; then :; else status=$?; fi
    boundary stop
    if (( status != 0 )); then
        boundary discard
        exit "$status"
    fi
    if check; then
        boundary accept
        cat "$tmp"
        echo "pinned.sh: cpus $cpus idle before and after (attempt $attempt)" >&2
        exit 0
    fi
    boundary discard
    echo "pinned.sh: cpus $cpus busy after run (attempt $attempt); discarding it" >&2
done
echo "pinned.sh: no valid run on cpus $cpus" >&2
exit 75

#!/bin/bash
























set -euo pipefail
publish_status() {
    local target=$1 result=$2 temp="$1.tmp.$$"
    printf '%s\n' "$result" > "$temp" && mv -f -- "$temp" "$target"
}

if [[ ${1:-} == --supervise ]]; then
    status_file=$2
    shift 2
    trap 'publish_status "$status_file" "$?"' EXIT
    worker=
    stopping=0
    stop_worker() {
        stopping=1
        if [[ -n "$worker" ]]; then
            kill -TERM "$worker" 2>/dev/null || :
            wait "$worker" || :
            exit 143
        fi
    }
    trap stop_worker TERM
    "$@" &
    worker=$!
    if (( stopping )); then stop_worker; fi
    wait "$worker"
    exit 0
fi

base=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
RESERVE_GB=${RESERVE_GB:-0}
name=$1; watch=$2; tmo=$3; mem=$4; shift 4
[ "$1" = "--" ] && shift
mkdir -p "$base" "$watch"
log="$base/$name.log"
rm -f "$base/$name.exit"
avail_gb() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
waited=0
while [ $(( $(avail_gb) - mem )) -lt "$RESERVE_GB" ]; do
    if [ "$waited" -ge 7200 ]; then publish_status "$base/$name.exit" no-memory; echo "gave up: not enough memory"; exit 1; fi
    [ "$waited" -eq 0 ] && echo "waiting for memory: $(avail_gb) GB available, need $mem + $RESERVE_GB"
    sleep 30; waited=$((waited + 30))
done
worker=("$@")
scope_status=1
if command -v systemd-run >/dev/null 2>&1; then
    scope_status=0
    timeout --kill-after=5s 30s systemd-run --user --scope -q true >/dev/null 2>&1 || scope_status=$?
    if (( scope_status == 124 || scope_status == 137 )); then
        printf 'systemd user-scope probe timed out (status %s)\n' "$scope_status" > "$log"
        publish_status "$base/$name.exit" "$scope_status"
        exit "$scope_status"
    fi
fi
if (( scope_status == 0 )); then
    worker=(systemd-run --user --scope -q --unit="nb-$name-$$" -p MemoryMax="${mem}G" -p MemorySwapMax=0
            choom -n 900 -- "${worker[@]}")
    scope="cap ${mem} GB"
else
    scope="no systemd scope; memory bounded by the allocation"
fi
: > "$log"
if [[ ${COOKE_LAUNCH_FOREGROUND:-0} == 1 ]]; then
    exec bash "$0" --supervise "$base/$name.exit" timeout --foreground --kill-after=30s "$tmo" "${worker[@]}" > "$log" 2>&1
fi
setsid nohup bash "$0" --supervise "$base/$name.exit" timeout --kill-after=30s "$tmo" "${worker[@]}" \
    > "$log" 2>&1 < /dev/null &
pid=$!
printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$pid" "$(date +%m-%d_%H:%M:%S)" "$watch" "$log" >> "$base/registry.tsv"
echo "started $name pid $pid ($scope) log $log"

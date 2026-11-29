#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source env.sh
artifact=${1:?image manifest}
dest=${2:?output directory}
runner=${PP_NATIVE_RUNNER:-run.py}
shift 2
mkdir -p -- "$dest"
instance="/sys/kernel/tracing/instances/ppmatting-native-$$"
cleanup() {
    sudo -n sh -c 'if test -d "$1"; then printf 0 > "$1/tracing_on"; rmdir "$1"; fi' sh "$instance"
}
trap cleanup EXIT
sudo -n sh -s -- "$instance" <<'ROOT'
set -eu
mkdir "$1"
printf mono_raw > "$1/trace_clock"
printf 1024 > "$1/buffer_size_kb"
printf 1 > "$1/events/amdxdna/enable"
printf 1 > "$1/tracing_on"
ROOT
taskset -c 3 "$PP_NATIVE_PY" "$runner" "$artifact" --output "$dest/alpha.f32" --passes 300     --timeline "$dest/timeline.csv" "$@" >"$dest/bench.log" 2>&1 &
worker=$!
printf '%s\n' "$worker" > "$dest/pid"
for count in {1..20}; do
    if [[ -s "$dest/bench.log" ]] || ! kill -0 "$worker" 2>/dev/null; then break; fi
    sleep 0.05
done
if kill -0 "$worker" 2>/dev/null; then
    xrt-smi examine -d 0000:c6:00.1 -r aie-partitions --batch >"$dest/xrt.log"
fi
status=0
wait "$worker" || status=$?
sudo -n sh -c 'printf 0 > "$1/tracing_on"; cat "$1/trace"' sh "$instance" >"$dest/ftrace.txt"
sudo -n sh -c 'cat "$1"/per_cpu/cpu*/stats' sh "$instance" >"$dest/ftrace-stats.txt"
if ((status == 0)); then
    "$PP_NATIVE_PY" ../analyze_trace.py "$dest/ftrace.txt" "$dest/timeline.csv" "$worker" >"$dest/summary.json"
fi
cat "$dest/bench.log"
exit "$status"

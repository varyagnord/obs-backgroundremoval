#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
artifact=${1:?compiled ELF and weights directory}
input=${2:?448x256 planar RGB float test frames}
report=${3:?output directory for metrics and trace}
repeats=${4:-300}
runner=${PP_XDNA_RUNNER:-"$root/npu/native-head/rust-native/target/release/ppmatting-xdna"}
cpu=${PP_BENCH_CPU:-$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')}
period=()
if [[ -n ${PP_BENCH_PERIOD_US:-} ]]; then period=(--period-us "$PP_BENCH_PERIOD_US"); fi
mkdir -p -- "$report"
printf '%s\n' "$cpu" > "$report/cpu"

instance="/sys/kernel/tracing/instances/ppmatting-bench-$$"
sudo -n mkdir -- "$instance"
cleanup() {
    sudo -n sh -c 'echo 0 > "$1/tracing_on"; rmdir -- "$1"' sh "$instance"
}
trap cleanup EXIT
sudo -n sh -s -- "$instance" <<'ROOT'
set -eu
printf '0\n' > "$1/tracing_on"
printf 'mono_raw\n' > "$1/trace_clock"
printf '1024\n' > "$1/buffer_size_kb"
printf '1\n' > "$1/events/amdxdna/xdna_job/enable"
printf '1\n' > "$1/tracing_on"
ROOT

taskset -c "$cpu" "$runner" --weights "$artifact/weights.u16le" --cycle-frames "${period[@]}" \
    "$artifact/ppmatting-317.elf" "$input" "$report/alpha.f32" "$repeats" \
    > "$report/benchmark.json" &
pid=$!
status=0
wait "$pid" || status=$?
sudo -n sh -c 'echo 0 > "$1/tracing_on"; cat "$1/trace"' sh "$instance" > "$report/xdna.trace"
if ((status != 0)); then exit "$status"; fi

python3 "$root/verify-xdna-trace.py" "$report/xdna.trace" "$report/benchmark.json" "$pid" \
    > "$report/xdna.json"
cat "$report/benchmark.json" "$report/xdna.json"

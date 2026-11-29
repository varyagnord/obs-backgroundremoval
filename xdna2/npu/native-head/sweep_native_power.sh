#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source env.sh
device=0000:c6:00.1
image=${1:?native RGB ELF}
output=${2:?output directory}
shift 2
mkdir -p -- "$output"
xrt="$XILINX_XRT/bin/xrt-smi"
current_mode() {
    "$xrt" examine -d "$device" -r platform --batch | awk '/Power Mode/{print $NF}'
}
initial=$(current_mode)
case "$initial" in
    default|balanced|powersaver|performance|turbo) ;;
    *) printf 'Unsupported initial power mode %s\n' "$initial" >&2; exit 2 ;;
esac
if ! "$xrt" examine -d "$device" -r aie-partitions --batch | rg -q 'No hardware contexts running'; then
    printf 'An XDNA context is already active\n' >&2
    exit 3
fi
restore() {
    sudo -n "$xrt" configure -d "$device" --pmode "$initial" --batch >"$output/restored.log" 2>&1 || return
    "$xrt" examine -d "$device" -r platform --batch >>"$output/restored.log"
}
trap restore EXIT
trap 'exit 130' INT TERM
for entry in default-before performance turbo default-after; do
    mode=${entry%%-*}
    sudo -n "$xrt" configure -d "$device" --pmode "$mode" --batch >>"$output/configure.log" 2>&1
    if [[ $(current_mode) != "$mode" ]]; then
        printf 'XRT did not apply power mode %s\n' "$mode" >&2
        exit 4
    fi
    mkdir -p -- "$output/$entry"
    "$xrt" examine -d "$device" -r platform --batch >"$output/$entry/platform.log"
    PP_NATIVE_RUNNER=run_coarse.py ./native_profile.sh "$image" "$output/$entry" "$@"
    cmp "$output/default-before/alpha.f32" "$output/$entry/alpha.f32"
done

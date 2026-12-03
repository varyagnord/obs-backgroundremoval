#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
umask 077

src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
dist=$(realpath -e -- "${1:?package directory}")
fixture=$(realpath -e -- "${2:?local video containing a moving person}")
report=$(realpath -m -- "${3:?fresh report directory}")
version=$(cat "$src/VERSION")
name=obs-ppmatting-xdna
archive="$name-$version-fedora45-x86_64"
mkdir -- "$report"
mkdir -- "$report/"{rpm,zip,empty}
(cd "$dist" && sha256sum -c SHA256SUMS)
rpm2cpio "$dist/$name-$version-1.fc45.x86_64.rpm" > "$report/payload.cpio"
(cd "$report/rpm" && cpio -idm --quiet) < "$report/payload.cpio"
rm -- "$report/payload.cpio"
unzip -tq "$dist/$archive.zip"
unzip -q "$dist/$archive.zip" -d "$report/zip"
plugin="$report/zip/$archive/$name"
(cd "$plugin" && sha256sum -c SHA256SUMS)
g++ -std=c++20 -I/usr/include/obs "$src/verify-properties.cpp" $(pkg-config --cflags --libs libobs) -o "$report/verify-properties"

# Hide local installations that might satisfy a missing package dependency.
unshare -Ur -m bash -s -- "$report" "$src" "$plugin" "$fixture" <<'TEST'
set -euo pipefail
report=$1 src=$2 plugin=$3 fixture=$4
if [[ -d /opt/xilinx/xrt ]]; then
    mount --bind "$report/empty" /opt/xilinx/xrt
fi
for host_plugin in /usr/lib64/obs-plugins/obs-backgroundremoval.so /usr/lib/x86_64-linux-gnu/obs-plugins/obs-backgroundremoval.so; do
    if [[ -f "$host_plugin" ]]; then mount --bind /dev/null "$host_plugin"; fi
done
unset LD_PRELOAD LD_LIBRARY_PATH
name=obs-ppmatting-xdna
rpm_module="$report/rpm/usr/lib64/obs-plugins/$name.so"
rpm_assets="$report/rpm/usr/share/obs/obs-plugins/$name"
diff -qr "$rpm_assets" "$plugin/data"
for kind in rpm zip; do
    case "$kind" in
        rpm) module=$rpm_module; assets=$rpm_assets ;;
        zip) module="$plugin/bin/64bit/$name.so"; assets="$plugin/data" ;;
    esac
    for library in "$module" "$assets/cpu/ppmatting-cpu.so" "$assets/cpu/ppmatting-sparse-cache.so" "$assets/xrt/libppmatting_xdna.so"; do
        ldd "$library"
    done > "$report/$kind-libs.txt"
    if rg -q 'not found' "$report/$kind-libs.txt"; then exit 1; fi
    rg -F "$report/$kind/" "$report/$kind-libs.txt" | rg 'libonnxruntime|libopenvino|libxrt_coreutil'
    if readelf -d "$module" | rg 'NEEDED.*(xrt|ppmatting_xdna)'; then exit 1; fi
    "$report/verify-properties" "$module" "$assets" > "$report/$kind-properties.txt" 2>&1
    rg '^npu|^cpu' "$report/$kind-properties.txt"
done
for mode in cpu npu; do
    expected=$mode
    if [[ $mode == npu ]]; then expected=${PP_OBS_NPU_EXPECT_DEVICE:-cpu}; fi
    PP_OBS_EXECUTABLE=/usr/bin/obs PP_OBS_FPS=30 PP_OBS_DEVICE="$mode" PP_OBS_EXPECT_DEVICE="$expected" \
        PP_OBS_ENCODER=x264 PP_OBS_TIMELINE=1 "$src/test-obs.sh" "$plugin" "$fixture" "$report/obs-$mode" > "$report/obs-$mode-test.log" 2>&1
    if [[ $expected == cpu ]]; then
        rg -F 'OpenVINO alpha output: R8' "$report/obs-$mode/obs.log"
    fi
done
TEST

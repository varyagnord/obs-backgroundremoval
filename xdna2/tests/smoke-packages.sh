#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
umask 077

src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
dist=$(realpath -e -- "${1:?package directory}")
fixture=$(realpath -e -- "${2:?local video containing a person}")
report=$(realpath -m -- "${3:?fresh report directory}")
version=$(cat "$src/VERSION")
name=obs-ppmatting-xdna
archive="$name-$version-linux-x86_64"
mkdir -- "$report"
mkdir -- "$report/"{rpm,deb,zip,empty}
(cd "$dist" && sha256sum -c SHA256SUMS)
rpm2cpio "$dist/$name-$version-1.x86_64.rpm" | (cd "$report/rpm" && cpio -idm --quiet)
dpkg-deb -x "$dist/${name}_${version}_amd64.deb" "$report/deb"
unzip -q "$dist/$archive.zip" -d "$report/zip"
plugin="$report/zip/$archive/$name"
g++ -std=c++20 -I/usr/include/obs "$src/verify-properties.cpp" $(pkg-config --cflags --libs libobs) -o "$report/verify-properties"

# The temporary mount namespace hides an existing host XRT installation.
# An earlier OBS filter can preload the host ONNX Runtime by SONAME.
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
for kind in rpm deb zip; do
    case "$kind" in
        rpm) module="$report/rpm/usr/lib64/obs-plugins"; assets="$report/rpm/usr/share/obs/obs-plugins/obs-ppmatting-xdna" ;;
        deb) module="$report/deb/usr/lib/x86_64-linux-gnu/obs-plugins"; assets="$report/deb/usr/share/obs/obs-plugins/obs-ppmatting-xdna" ;;
        zip) module="$plugin/bin/64bit"; assets="$plugin/data" ;;
    esac
    ldd "$module/obs-ppmatting-xdna.so" >"$report/$kind-libs.txt"
    if rg -q 'not found' "$report/$kind-libs.txt"; then exit 1; fi
    rg -F "$report/$kind/" "$report/$kind-libs.txt" | rg 'libxrt_coreutil|libonnxruntime'
    "$report/verify-properties" "$module/obs-ppmatting-xdna.so" "$assets" >"$report/$kind-properties.txt" 2>&1
    rg '^npu|^cpu' "$report/$kind-properties.txt"
done
for mode in npu cpu; do
    fps=30
    if [[ "$mode" == npu ]]; then fps=60; fi
    PP_OBS_FPS="$fps" PP_OBS_DEVICE="$mode" PP_OBS_ENCODER=vaapi PP_OBS_TIMELINE=1 \
        "$src/test-obs.sh" "$plugin" "$fixture" "$report/obs-$mode" >"$report/obs-$mode-test.log" 2>&1
done
TEST

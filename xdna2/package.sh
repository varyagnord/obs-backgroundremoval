#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
umask 022

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
payload=$(realpath -e -- "${1:?Usage: package.sh OBS_PLUGIN_DIR XRT_PREFIX ORT_RUNTIME_DIR OUTPUT_DIR}")
xrt=$(realpath -e -- "${2:?specify the XRT installation prefix}")
ort=$(realpath -e -- "${3:?specify the ONNX Runtime 1.26.0 runtime and notices directory}")
out=$(realpath -m -- "${4:?specify an output directory}")
version=$(cat "$root/VERSION")
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
name=obs-ppmatting-xdna
archive="$name-$version-linux-x86_64"

for tool in patchelf rpmbuild dpkg-deb zip; do
    command -v "$tool" >/dev/null
done
(
    cd "$payload"
    sha256sum -c "$root/tests/verified-installed.sha256"
)
mkdir -p -- "$out"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT

portable="$stage/$archive/$name"
bin="$portable/bin/64bit"
data="$portable/data"
notices="$portable/licenses"
mkdir -p -- "$bin/lib" "$data/locale" "$notices"
install -m 755 "$payload/bin/64bit/$name.so" "$payload/bin/64bit/libppmatting_xdna.so" "$bin/"
install -m 644 "$payload/data/"{matte.effect,ppmatting.elf,ppmatting.onnx,weights.u16le} "$data/"
install -m 644 "$payload/data/locale/"{en-US,ru-RU}.ini "$data/locale/"
install -m 644 "$root/../LICENSES/GPL-3.0-or-later.txt" "$notices/"
install -m 644 "$root/../LICENSES/Apache-2.0.txt" "$notices/"
install -m 644 "$xrt/license/LICENSE" "$notices/XRT-LICENSE.txt"
install -m 644 "$xrt/share/doc/NOTICE" "$notices/XRT-NOTICE.txt"
install -m 644 "$ort/LICENSE" "$notices/ONNX-Runtime-LICENSE.txt"
install -m 644 "$ort/ThirdPartyNotices.txt" "$notices/ONNX-Runtime-ThirdPartyNotices.txt"
install -m 644 "$root/docs/LICENSING.md" "$notices/"
install -m 644 "$root/docs/"{INSTALL,INSTALL.ru}.md "$stage/$archive/"

for lib in libxrt_coreutil.so.2 libxrt_core.so.2 libxrt_driver_xdna.so.2; do
    install -m 755 "$xrt/lib/$lib" "$bin/lib/$lib"
    patchelf --set-rpath '$ORIGIN' "$bin/lib/$lib"
done
install -m 755 "$ort/libonnxruntime.so.1.26.0" "$bin/lib/libonnxruntime.so.1"
install -m 755 "$ort/libonnxruntime_providers_shared.so" "$bin/lib/"
patchelf --set-rpath '$ORIGIN/lib:/opt/xilinx/xrt/lib' "$bin/libppmatting_xdna.so"
patchelf --set-rpath '$ORIGIN:$ORIGIN/lib' "$bin/$name.so"
(
    cd "$portable"
    find bin data licenses -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
)
(
    cd "$stage"
    zip -qr "$out/$archive.zip.tmp" "$archive"
    mv -- "$out/$archive.zip.tmp" "$out/$archive.zip"
)

install_system_layout() {
    local prefix=$1 libdir=$2
    local plugins="$prefix$libdir/obs-plugins"
    local share="$prefix/usr/share/obs/obs-plugins/$name"
    local doc="$prefix/usr/share/doc/$name"
    mkdir -p "$plugins/$name" "$share" "$doc"
    install -m 755 "$bin/$name.so" "$plugins/$name.so"
    install -m 755 "$bin/libppmatting_xdna.so" "$plugins/$name/"
    cp -a "$bin/lib" "$plugins/$name/"
    cp -a "$data/." "$share/"
    cp -a "$notices" "$doc/"
    install -m 644 "$root/docs/"{INSTALL,INSTALL.ru}.md "$doc/"
    patchelf --set-rpath "\$ORIGIN/$name:\$ORIGIN/$name/lib" "$plugins/$name.so"
}

deb="$stage/deb"
install_system_layout "$deb" /usr/lib/x86_64-linux-gnu
mkdir -p "$deb/DEBIAN"
cat >"$deb/DEBIAN/control" <<CONTROL
Package: $name
Version: $version
Section: video
Priority: optional
Architecture: amd64
Maintainer: Varyag Nord <varyagnord@users.noreply.github.com>
Depends: obs-studio (>= 32.2), libc6 (>= 2.38), libstdc++6 (>= 13.2), libgcc-s1, libgbm1, libdrm-amdgpu1, libegl1, libgl1, libuuid1
Homepage: https://github.com/varyagnord/obs-backgroundremoval
Description: PP-MattingV2 alpha matting filter for native OBS Studio
 Real-time background removal using an AMD XDNA2 NPU with a CPU mode.
CONTROL
dpkg-deb --root-owner-group -Zxz --build "$deb" "$out/${name}_${version}_amd64.deb"

rpm_stage="$stage/rpm"
rpm_build="$stage/rpmbuild"
install_system_layout "$rpm_stage" /usr/lib64
mkdir -p "$rpm_build/"{BUILD,BUILDROOT,RPMS,SOURCES,SPECS,SRPMS}
tar -C "$rpm_stage" -czf "$rpm_build/SOURCES/payload.tar.gz" usr
rpmbuild -bb --define "_topdir $rpm_build" --define "_rpmdir $out" \
    --define "_rpmfilename %{NAME}-%{VERSION}-%{RELEASE}.%{ARCH}.rpm" \
    --define "plugin_version $version" "$root/packaging/obs-ppmatting-xdna.spec"

(
    cd "$out"
    sha256sum -- "$archive.zip" "${name}_${version}_amd64.deb" "$name-$version-1.x86_64.rpm" > SHA256SUMS
)

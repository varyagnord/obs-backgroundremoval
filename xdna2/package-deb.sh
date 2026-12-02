#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
umask 022

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
payload=$(realpath -e -- "${1:?Usage: package-deb.sh NATIVE_DEB_PAYLOAD FEDORA_ZIP_PLUGIN OUTPUT_DIR}")
runtime=$(realpath -e -- "${2:?Inner plugin directory from the validated Fedora ZIP}")
out=$(realpath -m -- "${3:?Output directory}")
version=$(cat "$root/VERSION")
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
name=obs-ppmatting-xdna
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT

(cd "$payload" && sha256sum --quiet -c SHA256SUMS)
(cd "$runtime" && sha256sum --quiet -c SHA256SUMS)
# The CPU model and NPU image must match the data used on Fedora.
for model in ppmatting.onnx ppmatting.elf weights.u16le cpu/ppmatting-int8.{onnx,bin,xml,sparse.zst}; do
    cmp -- "$payload/data/$model" "$runtime/data/$model"
done
test "$(patchelf --print-needed "$payload/data/cpu/ppmatting-sparse-cache.so" | sed -n '/^libcrypto\.so/p')" = libcrypto.so.3

plugins="$stage/usr/lib/x86_64-linux-gnu/obs-plugins"
data="$stage/usr/share/obs/obs-plugins/$name"
docs="$stage/usr/share/doc/$name"
mkdir -p "$stage/DEBIAN" "$plugins/$name" "$data" "$docs" "$out"
install -m 755 "$payload/bin/64bit/$name.so" "$plugins/"
cp -a "$runtime/bin/64bit/lib" "$plugins/$name/"
cp -a "$payload/data/." "$data/"
install -m 755 "$runtime/data/xrt/"{libxrt_coreutil.so.2,libxrt_core.so.2,libxrt_driver_xdna.so.2} "$data/xrt/"
cp -a "$runtime/licenses" "$docs/"
install -m 644 "$root/docs/"{INSTALL,INSTALL.ru}.md "$docs/"
patchelf --set-rpath "\$ORIGIN/$name/lib" "$plugins/$name.so"
patchelf --set-rpath '$ORIGIN' "$data/xrt/libppmatting_xdna.so"
installed_size=$(du --apparent-size -sk "$stage/usr" | cut -f1)
cat > "$stage/DEBIAN/control" <<CONTROL
Package: $name
Version: $version
Section: video
Priority: optional
Architecture: amd64
Installed-Size: $installed_size
Maintainer: Varyag Nord <varyagnord@users.noreply.github.com>
Depends: obs-studio (>= 30.2.3), libobs0t64 (>= 30.2.3), libc6 (>= 2.38), libstdc++6 (>= 14), libgcc-s1, libegl1, libgl1, libgbm1, libdrm-amdgpu1, libuuid1, libssl3t64, libzstd1
Homepage: https://github.com/varyagnord/obs-backgroundremoval
Description: PP-MattingV2 background removal filter for OBS Studio
 OpenVINO CPU acceleration with a bundled model and optional AMD XDNA2 mode.
 Built for native OBS Studio on Debian and Ubuntu amd64.
CONTROL
(
    cd "$stage"
    find usr -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum > DEBIAN/md5sums
)
dpkg-deb --root-owner-group -Zzstd -z9 --build "$stage" "$out/${name}_${version}_amd64.deb"

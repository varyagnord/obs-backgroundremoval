#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
umask 022

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
payload=$(realpath -e -- "${1:?Usage: package.sh OBS_PLUGIN_DIR PREVIOUS_RELEASE_ZIP OUTPUT_DIR}")
previous=$(realpath -e -- "${2:?specify the xdna-v0.1.0 ZIP containing XRT and ONNX Runtime}")
out=$(realpath -m -- "${3:?specify an output directory}")
version=$(cat "$root/VERSION")
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
name=obs-ppmatting-xdna
archive="$name-$version-fedora45-x86_64"

for tool in patchelf rpmbuild unzip zip; do
    command -v "$tool" >/dev/null
done
# This is the published xdna-v0.1.0 ZIP. Only its separately licensed
# dependency libraries and notices are carried forward.
printf '%s  %s\n' 1168ee84bbd5ce2111227dbc7154451db8c59e04e83dadeddfc5053de69f0913 "$previous" | sha256sum --quiet -c -
(
    cd "$payload"
    sha256sum --quiet -c "$root/tests/verified-installed.sha256"
)
mkdir -p -- "$out"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT

portable="$stage/$archive/$name"
bin="$portable/bin/64bit"
data="$portable/data"
notices="$portable/licenses"
mkdir -p -- "$bin/lib" "$data" "$notices"
install -m 755 "$payload/bin/64bit/$name.so" "$bin/"
cp -a "$payload/data/." "$data/"
source="$name-0.1.0-linux-x86_64/$name"
for lib in libonnxruntime.so.1 libonnxruntime_providers_shared.so; do
    unzip -p "$previous" "$source/bin/64bit/lib/$lib" > "$bin/lib/$lib"
    chmod 755 "$bin/lib/$lib"
done
for lib in libxrt_coreutil.so.2 libxrt_core.so.2 libxrt_driver_xdna.so.2; do
    unzip -p "$previous" "$source/bin/64bit/lib/$lib" > "$data/xrt/$lib"
    chmod 755 "$data/xrt/$lib"
done
for notice in XRT-LICENSE.txt XRT-NOTICE.txt ONNX-Runtime-LICENSE.txt ONNX-Runtime-ThirdPartyNotices.txt; do
    unzip -p "$previous" "$source/licenses/$notice" > "$notices/$notice"
done
install -m 644 "$root/../LICENSES/"{GPL-3.0-or-later,Apache-2.0}.txt "$notices/"
install -m 644 "$root/docs/LICENSING.md" "$notices/"
install -m 644 "$root/docs/"{INSTALL,INSTALL.ru}.md "$stage/$archive/"
patchelf --set-rpath '$ORIGIN' "$data/xrt/libppmatting_xdna.so"
patchelf --set-rpath '$ORIGIN/lib' "$bin/$name.so"
(
    cd "$portable"
    find bin data licenses -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
)
(
    cd "$stage"
    zip -qr "$out/$archive.zip.tmp" "$archive"
    mv -- "$out/$archive.zip.tmp" "$out/$archive.zip"
)

rpm_stage="$stage/rpm"
rpm_build="$stage/rpmbuild"
plugins="$rpm_stage/usr/lib64/obs-plugins"
share="$rpm_stage/usr/share/obs/obs-plugins/$name"
doc="$rpm_stage/usr/share/doc/$name"
mkdir -p "$plugins/$name" "$share" "$doc"
install -m 755 "$bin/$name.so" "$plugins/"
cp -a "$bin/lib" "$plugins/$name/"
cp -a "$data/." "$share/"
cp -a "$notices" "$doc/"
install -m 644 "$root/docs/"{INSTALL,INSTALL.ru}.md "$doc/"
patchelf --set-rpath "\$ORIGIN/$name/lib" "$plugins/$name.so"
mkdir -p "$rpm_build/"{BUILD,BUILDROOT,RPMS,SOURCES,SPECS,SRPMS}
tar -C "$rpm_stage" -czf "$rpm_build/SOURCES/payload.tar.gz" usr
rpmbuild -bb --define "_topdir $rpm_build" --define "_rpmdir $out" \
    --define "_rpmfilename %{NAME}-%{VERSION}-%{RELEASE}.%{ARCH}.rpm" \
    --define "plugin_version $version" "$root/packaging/obs-ppmatting-xdna.spec"

(
    cd "$out"
    sha256sum -- "$archive.zip" "$name-$version-1.fc45.x86_64.rpm" > SHA256SUMS
)

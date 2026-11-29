Name: obs-ppmatting-xdna
Version: %{plugin_version}
Release: 1
Summary: PP-MattingV2 alpha matting filter for native OBS Studio
License: GPL-3.0-or-later AND Apache-2.0 AND MIT
URL: https://github.com/varyagnord/obs-backgroundremoval
Source0: payload.tar.gz
ExclusiveArch: x86_64
AutoReqProv: no
Requires: obs-studio >= 32.2
Requires: libobs.so.30()(64bit)
Requires: glibc >= 2.38
Requires: libstdc++ >= 13.2
Requires: libgcc, libdrm, libuuid, mesa-libgbm
Requires: libglvnd-egl, libglvnd-glx
%global debug_package %{nil}
%global __os_install_post %{nil}

%description
Real-time background removal using an AMD XDNA2 NPU with a CPU mode.
Requires a supported NPU, kernel driver and firmware for the NPU mode.

%prep
%setup -q -c -T

%build

%install
mkdir -p %{buildroot}
tar -C %{buildroot} -xf %{SOURCE0}

%files
%{_libdir}/obs-plugins/obs-ppmatting-xdna.so
%{_libdir}/obs-plugins/obs-ppmatting-xdna/
%{_datadir}/obs/obs-plugins/obs-ppmatting-xdna/
%doc %{_docdir}/obs-ppmatting-xdna/INSTALL.md
%doc %{_docdir}/obs-ppmatting-xdna/INSTALL.ru.md
%license %{_docdir}/obs-ppmatting-xdna/licenses/

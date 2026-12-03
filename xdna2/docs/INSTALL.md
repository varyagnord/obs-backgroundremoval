# Install PP-MattingV2 in OBS Studio

This release supports Fedora 45 x86-64 with native OBS Studio 32.2 or newer.
The amd64 DEB supports Debian 13 and Ubuntu 26.04 with native OBS Studio
30.2.3 or newer from the distribution repositories.
The optimized CPU path requires AVX2 and FMA. It dispatches to AVX-VNNI
where available. The archive includes the model, OpenVINO, ONNX Runtime and
XRT userspace libraries. OBS Studio and system graphics libraries are
installed separately.

1. Quit OBS. If you already installed the ZIP manually, move its old
   plugin directory out of the OBS plugins folder before installing the RPM.
2. Open the RPM in the software installer, or run the command below.
3. Start OBS, open a video source's **Filters** and add the **PP-MattingV2**
   effect filter. Choose **CPU** on Intel and **NPU** on a supported AMD XDNA2
   system.

```bash
sudo dnf install ./obs-ppmatting-xdna-0.2.3-1.fc45.x86_64.rpm
```

On Debian 13 or Ubuntu 26.04, open the DEB in the software installer or run:

```bash
sudo apt install ./obs-ppmatting-xdna_0.2.3_amd64.deb
```

For installation on Fedora without administrator privileges, download the ZIP.
Extract the inner `obs-ppmatting-xdna` folder into
`${XDG_CONFIG_HOME:-$HOME/.config}/obs-studio/plugins/` so that
`obs-ppmatting-xdna/bin/64bit/` and `obs-ppmatting-xdna/data/` are side by side.
Use one installation method. To uninstall, remove that folder or run
`sudo dnf remove obs-ppmatting-xdna` on Fedora or
`sudo apt remove obs-ppmatting-xdna` on Debian or Ubuntu.

Verify downloads with the release's `SHA256SUMS`. The ZIP includes a second
manifest inside the plugin folder. AMD XDNA2 requires the host kernel driver
and firmware. AMD MIGraphX requires a compatible system ONNX Runtime build
with the MIGraphX provider and ROCm. The Windows x64 ZIP is available in [0.2.2](https://github.com/varyagnord/obs-backgroundremoval/releases/tag/xdna-v0.2.2). macOS and Flatpak require separate builds.

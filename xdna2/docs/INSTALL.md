# Install PP-MattingV2 in OBS Studio

This release supports native OBS Studio 32.2 or newer on Fedora 45 x86-64.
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
sudo dnf install ./obs-ppmatting-xdna-0.2.0-1.fc45.x86_64.rpm
```

For installation without administrator privileges, download the ZIP.
Extract the inner `obs-ppmatting-xdna` folder into
`${XDG_CONFIG_HOME:-$HOME/.config}/obs-studio/plugins/` so that
`obs-ppmatting-xdna/bin/64bit/` and `obs-ppmatting-xdna/data/` are side by side.
Use one installation method. To uninstall, remove that folder or run
`sudo dnf remove obs-ppmatting-xdna`.

Verify downloads with the release's `SHA256SUMS`. The ZIP includes a second
manifest inside the plugin folder. AMD XDNA2 requires the host kernel driver
and firmware. AMD MIGraphX requires a compatible system ONNX Runtime build
with the MIGraphX provider and ROCm. This release's OBS package is for
native Fedora, with separate builds required for Windows, macOS and Flatpak.

# Install PP-MattingV2 for AMD XDNA2

Use native **OBS Studio 32.2 on Linux x86-64**. Hardware tests use a Ryzen AI 9 HX 470, Radeon 890M, kernel 7.3.4 and XRT 2.27. The NPU backend needs a working `amdxdna` kernel driver, device firmware and access to `/dev/accel/accel0`. The plugin bundles its application runtime, model, packed weights and XDNA2 program. Flatpak, other operating systems and other NPU variants are outside this preview's validation.

1. Close OBS.
2. Install **one** of the distributions below. Keep a backup of any user installation you replace.
3. Start OBS and open **Filters** on a video source. Add **PP-MattingV2 Background Removal** to its effect filters. Leave **NPU (AMD XDNA2)** selected or choose **CPU** to run without an NPU.

| Download | Install | Remove |
| --- | --- | --- |
| Fedora x86-64 RPM | Open the RPM with your software installer or run `sudo dnf install ./obs-ppmatting-xdna-0.1.0-1.x86_64.rpm` | `sudo dnf remove obs-ppmatting-xdna` |
| amd64 DEB | Use your software installer or run `sudo apt install ./obs-ppmatting-xdna_0.1.0_amd64.deb` | `sudo apt remove obs-ppmatting-xdna` |
| Linux x86-64 ZIP | Extract and put the inner `obs-ppmatting-xdna` directory in `${XDG_CONFIG_HOME:-$HOME/.config}/obs-studio/plugins/` | Move that directory out of the OBS plugins directory |

The binary packages require `libobs.so.30`, glibc 2.38 or later and libstdc++ with `GLIBCXX_3.4.32` (GCC 13.2 or later). The DEB uses the native Debian-style OBS plugin paths. An OBS distribution with a different ABI or directory layout requires a build against that distribution.

The packaged ONNX Runtime provides CPU execution. **GPU (AMD MIGraphX)** additionally requires a MIGraphX-enabled ONNX Runtime 1.26 build, matching ROCm libraries and the AMD GPU driver. The tested Fedora setup used its native ONNX Runtime/MIGraphX packages and the original build from source. The binary archives primarily target NPU and CPU use.

Compare the download with the release's `SHA256SUMS`. The ZIP also contains a manifest for its plugin directory.

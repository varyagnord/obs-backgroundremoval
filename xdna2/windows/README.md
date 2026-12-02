# Building the Windows x64 package

`build.sh LLVM_MINGW OBS_SOURCE OBS_WINDOWS OPENVINO_WHEEL_ROOT LINUX_PLUGIN OUTPUT`
cross-builds the native x64 OBS DLL on Linux. It uses OBS and OpenVINO through
their C ABI. No C++ objects or allocation ownership cross those DLL boundaries.

| Input | Version | SHA-256 |
| --- | --- | --- |
| [LLVM-MinGW UCRT archive](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261117) | 20261117, Ubuntu 22.04 x86-64 | `e7a15a49a2ea95e9f3d8a9d0cfabe5052a4b10fb4777cc54de5a8c27b64bb701` |
| [OBS source tarball](https://codeload.github.com/obsproject/obs-studio/tar.gz/refs/tags/32.2.2) | 32.2.2 | `35d3cd0979d65664fada7119fdb612eca7c34b61a1623a330caec74bf72626c4` |
| [OBS Windows x64 ZIP](https://github.com/obsproject/obs-studio/releases/tag/32.2.2) | 32.2.2 | `4d6e40e3ab155f56b30de517380566a206d74b63cdf5ad49aa596924768f97e1` |
| [OpenVINO Windows x64 wheel](https://pypi.org/project/openvino/2026.5.0/#files) | 2026.5.0, CPython 3.12 | `230875c405c223e425bf979db09637f37e44cefe2897f5909c75a1a07b6a5c36` |
| [PP-MattingV2 Linux ZIP](https://github.com/varyagnord/obs-backgroundremoval/releases/tag/xdna-v0.2.0) | 0.2.0 | `720540b464c0d705d6c6893cd55f216cc390d859c68c3165639996164a36bdba` |

Extract each input first. Pass the inner `obs-ppmatting-xdna` directory of the
Linux ZIP as `LINUX_PLUGIN`. Only its checked IR and model weights are reused.
The OpenVINO wheel is an SDK and runtime source. Python is unnecessary at runtime.

The Windows port uses a pair of OBS staging surfaces to submit frame copies
before mapping the previous surface. It keeps one pending frame, retains the
last mask while new inference runs and skips inference for exact RGB repeats.
It shares the Linux host pixel kernels and reuses the Linux R8 mask shader.
OpenVINO chooses CPU kernels at runtime. The Windows build uses the regular
mixed INT8/FP32 IR.

Run `smoke.ps1 -ObsRoot OBS -Portrait MOTION_CLIP -Corridor EMPTY_CLIP -Report NEW_DIRECTORY`
in an interactive Windows VM profile. Install the tested ZIP in ProgramData
first. The smoke test uses a new OBS profile, two local video files and a
loopback WebSocket client. It samples alpha coverage and changes over time
and checks that OBS exits cleanly.

# Licenses and source materials

The XDNA2 filter code and packaging are distributed under GPL-3.0-or-later. The fork retains the original upstream notices. The source for the release is under `xdna2/` in the release tag.

| Component | License and attribution | Source |
| --- | --- | --- |
| PP-MattingV2 STDC1 model weights | Apache-2.0, PaddlePaddle Authors. This release uses Yakhyo's ONNX conversion of the PaddleSeg weights. The release specializes the dimensions to 448×256, folds the graph, rewrites operations for XDNA2 and derives packed BF16/BFP16 weights. | [PaddleSeg Matting](https://github.com/PaddlePaddle/PaddleSeg/tree/release/2.10/Matting), [PaddleSeg licensing clarification](https://github.com/PaddlePaddle/PaddleSeg/issues/3355), [ONNX export](https://github.com/yakhyo/ppmatting/releases/tag/weights) |
| ONNX Runtime 1.26.0 CPU runtime | MIT, Microsoft Corporation. The original license and consolidated third-party notices accompany the libraries. | [Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime), [1.26.0 wheel](https://pypi.org/project/onnxruntime/1.26.0/) |
| OpenVINO CPU runtime 2026.5 | Apache-2.0. OpenVINO and the bundled CPU plugin, oneDNN and oneTBB notices are included under `data/cpu/licenses`. | [OpenVINO](https://github.com/openvinotoolkit/openvino) |
| XRT client libraries and XDNA driver shim | Apache-2.0 userspace components, Xilinx and AMD. The XRT license and notice accompany the libraries. | [XRT](https://github.com/Xilinx/XRT/tree/fdb373b1a43cd44201c799b80e2dd38df68e86b1), [XDNA userspace driver](https://github.com/amd/xdna-driver) |
| GBM header | MIT-style permissive license, Intel Corporation. The header retains its original notice. | [Mesa GBM](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/gbm) |

The packages rely on the host OBS installation, kernel driver, firmware and graphics stack. They contain neither the AMD firmware nor external ROCm distribution files.

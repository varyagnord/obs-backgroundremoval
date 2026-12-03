# PP-MattingV2 XDNA2 filter

[Downloads](https://github.com/varyagnord/obs-backgroundremoval/releases/tag/xdna-v0.2.3) · [Installation](docs/INSTALL.md) · [Benchmarks](docs/BENCHMARKS.md) · [Licenses](docs/LICENSING.md) · [Русский](README.ru.md)

[Windows x64 release](https://github.com/varyagnord/obs-backgroundremoval/releases/tag/xdna-v0.2.2) · [Windows installation](windows/INSTALL.md)

The source filter is implemented in `filter.cpp`. The render path prepares RGB on the GPU and can share input buffers through DMA-BUF. The XRT bridge uses a common weight buffer and one-, two- or three-frame submissions. The model program runs on XDNA2. The worker queues fresh frames for mask generation and uploads each result for OBS compositing.

## Linux 0.2.3

The Intel Raptor Lake OpenVINO graph fuses the MLFF resize and feature operations, runs a sparse early backbone convolution, and writes the R8 mask directly from the final convolution. Linux retains the ordinary OpenVINO path for other supported CPUs and for an unusable optimized cache.

## Rebuild the filter

Install the native OBS development headers, a C++20 compiler, pkg-config, Rust, XRT 2.27 with AMD XDNA support, ONNX Runtime 1.26 headers and library, libdrm-amdgpu, EGL, OpenGL and GBM. The reference build used GCC 16, Rust 1.100, XRT commit `fdb373b1a43cd44201c799b80e2dd38df68e86b1` and ONNX Runtime 1.26 on Fedora.

The build accepts a compiled XDNA image named `ppmatting-317.elf`, its `weights.u16le` and the CPU/GPU ONNX. The release ZIP contains that same compiled image under the name `ppmatting.elf`. Set `PP_XRT_HEADERS` and `PP_XRT_LIB` to the matching XRT development files if you use a custom prefix.

```sh
mkdir -p verified-model
cp /path/to/plugin/data/ppmatting.elf verified-model/ppmatting-317.elf
cp /path/to/plugin/data/weights.u16le verified-model/
./build.sh verified-model /path/to/plugin/data/ppmatting.onnx
```

The output in `build/` uses the per-user OBS plugin layout. The build dynamically links the host ONNX Runtime. Use a MIGraphX-enabled build of that runtime to test GPU mode.

## Recompile the NPU program

The [0.1.0 release](https://github.com/varyagnord/obs-backgroundremoval/releases/tag/xdna-v0.1.0) includes `obs-ppmatting-xdna-model-build-inputs-0.1.0.tar.zst` with the read-only inputs used by the AIE graph builder. The documented graph changes can also be performed from the upstream ONNX using the tools and packers in this repository. Verify the archive first.

```sh
tar --zstd -xf obs-ppmatting-xdna-model-build-inputs-0.1.0.tar.zst
(cd model-build-inputs && sha256sum -c SHA256SUMS)
cp model-build-inputs/npu/mean-only.onnx npu/
cp model-build-inputs/npu/native-head/*.npz npu/native-head/
cp -R model-build-inputs/npu/stages-v2 npu/
export MLIR_AIE_INSTALL_DIR=/path/to/installed/mlir_aie
export PEANO_INSTALL_DIR=/path/to/llvm-aie
export PP_AIE_KERNELS=/path/to/mlir-aie/aie_kernels
export PP_NATIVE_PY=/path/to/python
./build-native.sh rebuilt-model --frame-triplets
./build.sh rebuilt-model model-build-inputs/ppmatting.onnx
```

The reference AIE toolchain uses MLIR-AIE 1.4.5 with the kernel sources at commit [86ca39d3](https://github.com/Xilinx/mlir-aie/tree/86ca39d361d3b24bebfd2f699131fabb8fa47fc4), Peano at [e587aea7](https://github.com/Xilinx/llvm-aie/tree/e587aea753468df60af2a9747f2ebb6d115d296d), and XRT 2.27 with `aiebu-asm`. The MLIR-AIE Python environment also needs NumPy and ONNX. Exact installed release hashes are in [verified-installed.sha256](tests/verified-installed.sha256).

## CPU build and release packaging

With GCC 16 and the OpenVINO 2026.5 wheel installed, set
`PP_OPENVINO_ROOT` to the wheel's `openvino` package directory and
`PP_CPU_OPT_MODEL` to the downloaded release ZIP's
`obs-ppmatting-xdna/data/cpu` directory. Run `build.sh` as above using a fresh
`PP_OBS_BUILD` directory. The regular CPU IR and the portable optimized
model are installed alongside the sparse cache for supported Intel CPUs.

`package.sh OBS_PLUGIN_DIR PREVIOUS_RELEASE_ZIP OUTPUT_DIR` creates the
RPM and ZIP from the verified release payload. It uses the published 0.1.0
ZIP for the pinned ONNX Runtime and XRT dependencies. The release manifest
pins the binaries and prebuilt model data used for packaging.

### Debian and Ubuntu

Build the DEB payload on Debian 13 amd64 with `libobs-dev`, GCC 14, OpenSSL 3
and the OpenVINO 2026.5 Linux SDK. Set `PP_ONNXRUNTIME_INCLUDE` to the ONNX
Runtime 1.26 development headers and `PP_ONNXRUNTIME_LIBRARY` to the bundled
`libonnxruntime.so.1` from the Fedora ZIP. Use the checked Fedora model files and
reuse its XDNA2 bridge with `PP_PGO_LIBRARY`. Set `PP_OPENVINO_ROOT` and
`PP_CPU_OPT_MODEL` as above. Pass the resulting payload and the extracted
Fedora plugin directory to `package-deb.sh PAYLOAD FEDORA_ZIP_PLUGIN OUTPUT`.
The DEB uses the Debian/Ubuntu OBS module and data paths.


## Test packages

`tests/smoke-packages.sh DIST MOTION_CLIP REPORT_DIRECTORY` checks both package layouts and runs the ZIP in stock OBS. The test uses a separate OBS profile and does not touch the camera. Set `PP_OBS_NPU_EXPECT_DEVICE=npu` when testing on an AMD XDNA2 host with firmware and a working driver.

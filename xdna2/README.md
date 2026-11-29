# PP-MattingV2 XDNA2 filter

[Downloads](https://github.com/varyagnord/obs-backgroundremoval/releases/tag/xdna-v0.1.0) · [Installation](docs/INSTALL.md) · [Benchmarks](docs/BENCHMARKS.md) · [Licenses](docs/LICENSING.md) · [Русский](README.ru.md)

The source filter is implemented in `filter.cpp`. The render path prepares RGB on the GPU and can share input buffers through DMA-BUF. The XRT bridge uses a common weight buffer and one-, two- or three-frame submissions. The model program runs on XDNA2. The worker queues fresh frames for mask generation and uploads each result for OBS compositing.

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

The release includes `obs-ppmatting-xdna-model-build-inputs-0.1.0.tar.zst` with the read-only inputs used by the AIE graph builder. The documented graph changes can also be performed from the upstream ONNX using the tools and packers in this repository. Verify the archive first.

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

## Test packages

`package.sh` takes the verified plugin directory, XRT prefix, ONNX Runtime 1.26 CPU wheel libraries and licenses directory, and an output directory. It changes the library search paths in the copied binaries to load the bundled runtimes. The model and NPU image are copied byte for byte.

`tests/smoke-packages.sh DIST MOTION_CLIP REPORT_DIRECTORY` checks hashes and libobs module registration in all three extracted package layouts. It then runs NPU and CPU recording tests in a separate OBS profile. Use a local clip with a visible person and a working Wayland or X11 session. The script uses a temporary mount namespace to test without the host XRT installation.

The reference packaging test used Fedora 45 for all three extracted layouts. The DEB was registered with libobs on that host. A clean rebuild reproduced both plugin libraries, the XDNA2 image and the packed weight buffer byte for byte. [Package test results](tests/package-validation.json)

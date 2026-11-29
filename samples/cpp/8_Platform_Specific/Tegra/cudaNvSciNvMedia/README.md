# cudaNvSciNvMedia

The preserved NVIDIA implementation measures two real workflows: NvMedia
2D RGBA-to-YUV420 blitting followed by a CUDA luma-to-grayscale kernel using
CPU staging, and the same operations using NvSciBuf imported CUDA arrays with
NvSciSync signaler/waiter fences in both directions. Allocation, NvMedia
registrations, CUDA imports, fence waits/signals, and cleanup are not stubbed.
See the preserved `cudaNvSciNvMedia_Readme.pdf` for NVIDIA's workflow.
`cuda_nv_sci_nv_media::run_demo(argc, argv)` exposes the sample and
`cuda_nv_sci_nv_media_demo.cpp` supplies the CLI.

## Supported cross-build and SDK

The upstream README explicitly supports **x86_64-to-aarch64 cross-builds
only**, not native aarch64 compilation. These Bazel rules implement that
workflow for **Linux Tegra**; the README's QNX listing is not a Bazel QNX port.
Use a matching NVIDIA Tegra/DRIVE SDK with the **legacy NvMedia Image/2D APIs**
(`NvMediaDeviceCreate`, `NvMediaImageCreateNew`, `NvMedia2DBlitEx`,
`NvMediaImageFillNvSciBufAttrs`, `NvMedia2DRegisterNvSciSyncObj`), target
`libnvmedia.so`, and NvSciBuf/NvSciSync development components. A Jetson SDK
without these components, or a newer SDK offering only the replacement
NvMedia APIs, cannot compile this source unchanged. Do not substitute
desktop libraries or claim generic JetPack compatibility.

The local, non-hermetic genrule invokes the SDK's nvcc and aarch64 compiler.
Set all paths **absolutely**, select an SDK-compatible compiler/toolkit, and
choose the real target GPU SM (`72` for Xavier requires a pre-CUDA-13 toolkit):

```sh
bazel build //samples/cpp/8_Platform_Specific/Tegra/cudaNvSciNvMedia:cuda_nv_sci_nv_media_demo_executable \
  --platforms=//samples/cpp/8_Platform_Specific/Tegra/cudaNvSciNvMedia:linux_aarch64 \
  --action_env=CUDA_HOME=/opt/cuda \
  --action_env=CUDA_SM=72 \
  --action_env=TARGET_SYSROOT=/opt/target-rootfs \
  --action_env=CROSS_CXX=/opt/toolchain/bin/aarch64-linux-gnu-g++ \
  --action_env=NVSCI_INCLUDE_DIR=/opt/target-rootfs/usr/include \
  --action_env=NVSCI_LIB_DIR=/opt/target-rootfs/usr/lib/aarch64-linux-gnu/nvidia \
  --action_env=NVMEDIA_INCLUDE_DIR=/opt/target-rootfs/usr/include \
  --action_env=NVMEDIA_LIB_DIR=/opt/target-rootfs/usr/lib/aarch64-linux-gnu/tegra
```

These paths are illustrative; SDK releases use different layouts. `CUDA_HOME`
must include `targets/aarch64-linux` and its target CUDA runtime. The sysroot
must include the target standard C/C++ development files and vendor dependencies.
The rule passes `--target-directory=aarch64-linux`, the cross compiler, and
compiler/linker sysroot options; it links **all actual sample translation units**
including `nvmedia_utils/`, `-lnvmedia`, `-lnvscibuf`, `-lnvscisync`, CUDA runtime
(via nvcc), and `-lcuda`. Link-only driver stubs default to
`CUDA_HOME/targets/aarch64-linux/lib/stubs`; override `CUDA_DRIVER_LIB_DIR` if
the SDK uses another aarch64 driver library directory. Vendor library
directories are link-time dependency search paths, not embedded host runtime
paths.

The upstream CMake erroneously lists nonexistent `imageKernels.cu` and
`cudaNvSciNvMedia.cpp`, and fails to stage `sample.cfg`. It is not copied.
The Bazel build uses `cuda_consumer.cu`, `nvmedia_producer.cpp`, `nvsci_setup.cpp`,
the migrated entrypoint, and every required utility instead.

## Deployment, configuration and real image input

Copy the built aarch64 ELF, `sample.cfg`, and `teapot.rgba` to the target.
BUILD declares both runtime files in `runtime_assets` and executable inputs;
cross-builds do not automatically install them on the target.

```sh
./cuda_nv_sci_nv_media_demo -cf=/path/sample.cfg -device=0 -iterations=100
```

`-h`/`--help` prints usage. Options use `name=value`; iterations must be
1 through `INT_MAX` (default 100). Without `-cf`, the CLI searches the working
directory, beside the executable, then the source package under
`BUILD_WORKSPACE_DIRECTORY`. Relative `inputfile` paths in a config resolve
**beside that config**, not against an unrelated working directory.
The supplied config specifies 1024x1024 packed RGBA input and block-linear
8-bit YUV420 output. The CUDA consumer requires block-linear output.
The target needs functional CUDA, NvSci and NvMedia runtime libraries,
their transitive SDK dependencies, and access to the Tegra GPU/2D engine.
Never add link-only CUDA driver stubs to the runtime library path.

Despite its `.rgba` name, upstream `teapot.rgba` is a **compressed SGI RGB
image**, not a 4194304-byte raw RGBA frame. The original loader would hit a
short read. The unmodified original asset is retained; the authored
`sgi_image.cpp` decoder expands its planar RLE channels to top-down packed
RGBA with opaque alpha before the real `NvMediaImagePutBits` call. Raw input
continues through the original loader. This is image-format handling, not
an NvMedia substitute.

The SDK-independent decoder checks both SGI literal and repeat packets,
uncompressed RGB, channel/orientation/alpha values, malformed lengths/offsets,
dimension mismatch, and decoding the actual upstream teapot:

```sh
bazel build //samples/cpp/8_Platform_Specific/Tegra/cudaNvSciNvMedia:sgi_image_test
```

This small local genrule requires host `g++` and runs the decoder tests as a
build action; it does not exercise CUDA/NvMedia. The original image output
option `WRITE_OUTPUT_IMAGE` in `cuda_consumer.cu` remains disabled. The demo
prints operation/allocation timings, not a numerical image-verification pass;
enabling that option writes `Grayscale_nvsci_out.ppm` and
`Grayscale_non-nvsci_out.ppm` in the working directory.

Required NVIDIA helper headers are vendored in `include/`, and all utility
sources/headers in `nvmedia_utils/`. Copied/derived C++/CUDA source retains the
complete NVIDIA BSD notices. Original `sample.cfg` retains its separate NVIDIA
notice unchanged, and the original PDF/image are preserved. New authored
build/interface/decoder/test files and this documentation carry CUI Xin MIT.
The migration also enforces surface-load/store allocation flags, rejects
invalid iterations/config paths, propagates header/library mismatch failures,
and frees owned array metadata.

## Local validation limits

WSL2 x86_64 package loading, Linux/aarch64 Bazel analysis (`--nobuild`), shell
syntax checks, CLI C++17 syntax checks, and **SGI decoder tests** succeeded.
The actual sample build failed at the missing `TARGET_SYSROOT` prerequisite.
No target sysroot/cross compiler, aarch64 CUDA target package, NvSci/NvMedia
SDK, or Tegra hardware is installed here. Consequently complete sample
compilation/linking, NvMedia/CUDA interop, timing, and GPU results remain
**unvalidated**. An analysis-only success is not a successful target build.

## License for new build files, interface, decoder, tests and documentation

MIT License

Copyright (c) 2026 CUI Xin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

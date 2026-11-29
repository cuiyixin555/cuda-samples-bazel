# cudaNvSciBufMultiplanar

The NVIDIA sample reconciles two real NvSciBuf image attribute lists, allocates
one block-linear Y/V/U image, imports it into CUDA twice, flips the input bits
on the CPU and back on CUDA surfaces, copies the result to `image_out.yuv`, and
compares the complete output against the input. No NvSci implementation is
emulated. `cuda_nv_sci_buf_multiplanar::run_demo` exposes the sample;
`cuda_nv_sci_buf_multiplanar_demo.cpp` is its CLI.

## Supported target and prerequisites

Linux **aarch64 Tegra with an integrated CUDA GPU** and a matching NVIDIA SDK
providing `nvscibuf.h`, `nvscisync.h`, `libnvscibuf.so`, and `libnvscisync.so`.
A generic desktop CUDA toolkit, WSL CUDA driver, or JetPack installation without
NvSci development components is not sufficient. Use a CUDA toolkit that supports
the selected GPU SM and the SDK's host compiler. For example, Xavier SM 72 needs
a toolkit that still supports that architecture; CUDA 13 removed pre-Turing SMs.
SM 87 is appropriate for Orin only when its installed SDK provides these APIs.
The upstream CMake excludes desktop SMs; its README's broad SM list does not
make desktop GPUs valid NvSci targets.

The local, non-hermetic Bazel genrule uses installed NVIDIA SDK components,
like other demos in this repository. It explicitly targets Linux/aarch64.
Set the following **absolute paths** through Bazel `--action_env`:

* `CUDA_HOME`: toolkit containing `bin/nvcc` and `targets/aarch64-linux`.
* `CUDA_SM`: the actual target GPU SM, e.g. `72` or `87`.
* `NVSCI_INCLUDE_DIR`, `NVSCI_LIB_DIR`: matching target headers and libraries.
* For x86_64 Linux cross-builds: `TARGET_SYSROOT` and `CROSS_CXX` (absolute
  SDK-compatible `aarch64-linux-gnu-g++` executable). The sysroot must contain
  the target C/C++ development files and all vendor library dependencies.
* Optionally `CUDA_DRIVER_LIB_DIR`: target `libcuda.so` directory. The default
  is the toolkit's **aarch64** link-only driver stubs.

Native Jetson example (adjust SDK paths and SM):

```sh
bazel run //samples/cpp/8_Platform_Specific/Tegra/cudaNvSciBufMultiplanar:cuda_nv_sci_buf_multiplanar_demo_executable \
  --action_env=CUDA_HOME=/usr/local/cuda \
  --action_env=CUDA_SM=87 \
  --action_env=NVSCI_INCLUDE_DIR=/usr/include \
  --action_env=NVSCI_LIB_DIR=/usr/lib/aarch64-linux-gnu/nvidia
```

For cross-compilation use `bazel build`, add:

```sh
--platforms=//samples/cpp/8_Platform_Specific/Tegra/cudaNvSciBufMultiplanar:linux_aarch64 \
--action_env=TARGET_SYSROOT=/opt/target-rootfs \
--action_env=CROSS_CXX=/opt/toolchain/bin/aarch64-linux-gnu-g++
```

This selects target constraints; `build.sh` performs the actual nvcc cross-build
using the aarch64 CUDA include/libraries and compiler/linker sysroot, not the
host's x86_64 CUDA libraries. Do not `bazel run` the resulting aarch64 ELF on
the cross-build host.

## Runtime assets and interface

`yuv_planar_img1.yuv` is the unmodified 518400-byte, 720x480, 8-bit Y/V/U
planar input. BUILD declares it in `runtime_assets` and the executable's inputs.
The CLI searches the working directory, beside the executable, then the source
package under `BUILD_WORKSPACE_DIRECTORY` (set by `bazel run`). No upstream
checkout or absolute developer path is required.

For deployment copy the built ELF and this input beside each other, or pass
an explicit input path:

```sh
./cuda_nv_sci_buf_multiplanar_demo /path/yuv_planar_img1.yuv /writable/image_out.yuv
```

Output defaults to the current directory. Invalid frame sizes and output paths
aliasing the input are rejected. A comparison mismatch exits unsuccessfully;
unsupported hardware is waived by the NVIDIA code, not reported as a pass.
On the target the loader must find real CUDA/NvSci libraries and their SDK
dependencies. Never put CUDA stub libraries on the runtime library path.

All required helper headers are vendored in `include/`; no shared `Common`
tree is assumed. The original NVIDIA sources retain their complete BSD
notices. Migration fixes the upstream chroma-row bit-flip length, propagates
comparison failures, replaces variable-length arrays, and releases CUDA
surfaces and owned resources. The upstream CMake is not copied: Bazel replaces
its build and asset-copy steps.

## Local validation limits

On WSL2 x86_64, Bazel package loading and Linux/aarch64 **analysis**
(`bazel build --nobuild ... --platforms=...:linux_aarch64`) succeeded, as did
`bash -n` and SDK-independent CLI C++17 syntax checks. `imageKernels.cu` alone
compiled with the local CUDA 13.3 toolkit for SM 87; this does **not** validate
NvSci headers, linking, target ABI, or hardware behavior.

An actual Bazel build failed at the missing `TARGET_SYSROOT` prerequisite.
The aarch64 CUDA target package, NvSci SDK, cross compiler, and target hardware
are unavailable here. Full target compilation/linking and GPU execution remain
**unvalidated**.

## License for new build files, interface and documentation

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

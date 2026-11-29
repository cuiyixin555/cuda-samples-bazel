<!--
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
-->

# simpleGLES_EGLOutput

CUDA updates a GLES vertex buffer and the EGLOutput/EGLStream path displays the mesh directly using DRM/KMS. `-file=ref_simpleGLES_EGLOutput.bin` runs the upstream CUDA-only binary comparison.

## Build and run

Requires Linux, Bazel, a CUDA toolkit with `nvcc` and EGL/GLES development headers and libraries. Requires libdrm development headers and library, access to a suitable DRM/KMS device and connector, NVIDIA EGL device, EGLOutput and EGLStream extensions, and CUDA graphics interop. On Orin the upstream instructions specify `sudo modprobe nvidia-drm modeset=1` before graphics mode. The graphics paths require a compatible NVIDIA Tegra integrated GPU and driver stack; Mesa EGL/GLES or a CUDA-capable discrete GPU alone is not sufficient. Toolkit and driver must support the target GPU architecture.

From the repository root:

```sh
bazel build //samples/cpp/8_Platform_Specific/Tegra/simpleGLES_EGLOutput:simpleGLES_EGLOutput_demo_executable
cd samples/cpp/8_Platform_Specific/Tegra/simpleGLES_EGLOutput
../../../../../bazel-bin/samples/cpp/8_Platform_Specific/Tegra/simpleGLES_EGLOutput/simpleGLES_EGLOutput_demo
```

Run from this sample directory: the upstream file lookup uses the working directory for shaders and reference data. To pass an option, append it to the executable invocation, for example `-file=ref_simpleGLES_EGLOutput.bin`. The packaged assets are included in the Bazel build inputs. If the toolkit default architecture does not suit the device, pass e.g. `--action_env=CUDA_ARCH=sm_87` to `bazel build` (select the actual device architecture). `nvcc` is found on `PATH` or at `/usr/local/cuda/bin/nvcc`; the local build uses the installed system libraries.

## Local validation limits

On WSL2 x86_64 with an Ada GPU and Mesa EGL/GLES, CUDA-only tests do not validate Tegra graphics interop. No graphics/EGLOutput runtime success is claimed. The Bazel target built with CUDA 13.3 after supplying locally extracted libdrm development files; the CUDA-only reference comparison passed once. DRM display was not tested.

## Upstream notices

Sources, shaders, data and the required `common/` helpers are copied from NVIDIA CUDA Samples. See `LICENSE.NVIDIA` and the notices in individual files. The CUDA kernel split and filename changes preserve the original implementation.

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

# EGLSync_CUDAEvent_Interop

Exercises EGLImage/CUDA image sharing and EGLSync/CUDA event synchronization between GLES and CUDA. The `-cpu` option uses CPU synchronization; `-h` lists width, height and iteration options.

## Build and run

Requires Linux, Bazel, a CUDA toolkit with `nvcc` and EGL/GLES development headers and libraries. Requires X11 and an NVIDIA Tegra EGL/GLES implementation exposing EGL image, fence and `EGL_NV_cuda_event`/CUDA event interop, plus a CUDA driver exporting `cuEventCreateFromEGLSync`. The graphics paths require a compatible NVIDIA Tegra integrated GPU and driver stack; Mesa EGL/GLES or a CUDA-capable discrete GPU alone is not sufficient. Toolkit and driver must support the target GPU architecture.

From the repository root:

```sh
bazel build //samples/cpp/8_Platform_Specific/Tegra/EGLSync_CUDAEvent_Interop:EGLSync_CUDAEvent_Interop_demo_executable
cd samples/cpp/8_Platform_Specific/Tegra/EGLSync_CUDAEvent_Interop
../../../../../bazel-bin/samples/cpp/8_Platform_Specific/Tegra/EGLSync_CUDAEvent_Interop/EGLSync_CUDAEvent_Interop_demo
```

Run from this sample directory: the upstream file lookup uses the working directory for shaders and reference data. To pass an option, append it to the executable invocation, for example `-cpu -width 256 -height 256 -itr 10`. The packaged assets are included in the Bazel build inputs. If the toolkit default architecture does not suit the device, pass e.g. `--action_env=CUDA_ARCH=sm_87` to `bazel build` (select the actual device architecture). `nvcc` is found on `PATH` or at `/usr/local/cuda/bin/nvcc`; the local build uses the installed system libraries.

## Local validation limits

On WSL2 x86_64 with an Ada GPU and Mesa EGL/GLES, CUDA-only tests do not validate Tegra graphics interop. No graphics/EGLOutput runtime success is claimed. CUDA 13.3 compiled this source locally, but linking against the WSL driver failed because it does not export `cuEventCreateFromEGLSync`; the target needs the Tegra driver implementation.

## Upstream notices

Sources, shaders, data and the required `common/` helpers are copied from NVIDIA CUDA Samples. See `LICENSE.NVIDIA` and the notices in individual files. The original implementations are retained.

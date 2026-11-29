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

# fluidsGLES

A CUDA/CUFFT two-dimensional fluid simulation renders particles through a CUDA-registered GLES buffer. Mouse input adds forces; `-file=ref_fluidsGLES.ppm` runs the upstream image comparison.

## Build and run

Requires Linux, Bazel, a CUDA toolkit with `nvcc` and EGL/GLES development headers and libraries. Requires X11, NVIDIA EGL/GLES with CUDA graphics interop, and CUFFT. The graphics paths require a compatible NVIDIA Tegra integrated GPU and driver stack; Mesa EGL/GLES or a CUDA-capable discrete GPU alone is not sufficient. Toolkit and driver must support the target GPU architecture.

From the repository root:

```sh
bazel build //samples/cpp/8_Platform_Specific/Tegra/fluidsGLES:fluidsGLES_demo_executable
cd samples/cpp/8_Platform_Specific/Tegra/fluidsGLES
../../../../../bazel-bin/samples/cpp/8_Platform_Specific/Tegra/fluidsGLES/fluidsGLES_demo
```

Run from this sample directory: the upstream file lookup uses the working directory for shaders and reference data. To pass an option, append it to the executable invocation, for example `-file=ref_fluidsGLES.ppm`. The packaged assets are included in the Bazel build inputs. If the toolkit default architecture does not suit the device, pass e.g. `--action_env=CUDA_ARCH=sm_87` to `bazel build` (select the actual device architecture). `nvcc` is found on `PATH` or at `/usr/local/cuda/bin/nvcc`; the local build uses the installed system libraries.

## Local validation limits

On WSL2 x86_64 with an Ada GPU and Mesa EGL/GLES, CUDA-only tests do not validate Tegra graphics interop. No graphics/EGLOutput runtime success is claimed. The Bazel target built with CUDA 13.3; graphics and image-comparison execution were not tested.

## Upstream notices

Sources, shaders, data and the required `common/` helpers are copied from NVIDIA CUDA Samples. See `LICENSE.NVIDIA` and the notices in individual files. The upstream `fluidsGLES.cpp` (here `fluidsGLES_demo.cpp`) and `fluidsGLES_kernels.h` carry legacy NVIDIA EULA notices, which are preserved verbatim; consult those terms as well. The original implementations are retained.

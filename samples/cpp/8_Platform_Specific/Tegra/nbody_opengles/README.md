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

# nbody_opengles

All-pairs gravitational n-body simulation with CUDA and GLES particle rendering. The upstream `-benchmark`, `-compare`, `-cpu`, `-numbodies`, and `-tipsy=galaxy_20K.bin` options remain available.

## Build and run

Requires Linux, Bazel, a CUDA toolkit with `nvcc` and EGL/GLES development headers and libraries. Graphics mode requires X11 and NVIDIA EGL/GLES with CUDA graphics interop. Benchmark and CPU-comparison modes do not require a graphics context. The graphics paths require a compatible NVIDIA Tegra integrated GPU and driver stack; Mesa EGL/GLES or a CUDA-capable discrete GPU alone is not sufficient. Toolkit and driver must support the target GPU architecture.

From the repository root:

```sh
bazel build //samples/cpp/8_Platform_Specific/Tegra/nbody_opengles:nbody_opengles_demo_executable
cd samples/cpp/8_Platform_Specific/Tegra/nbody_opengles
../../../../../bazel-bin/samples/cpp/8_Platform_Specific/Tegra/nbody_opengles/nbody_opengles_demo
```

Run from this sample directory: the upstream file lookup uses the working directory for shaders and reference data. To pass an option, append it to the executable invocation, for example `-benchmark -numbodies=1024 -i=2`. The packaged assets are included in the Bazel build inputs. If the toolkit default architecture does not suit the device, pass e.g. `--action_env=CUDA_ARCH=sm_87` to `bazel build` (select the actual device architecture). `nvcc` is found on `PATH` or at `/usr/local/cuda/bin/nvcc`; the local build uses the installed system libraries.

## Local validation limits

On WSL2 x86_64 with an Ada GPU and Mesa EGL/GLES, CUDA-only tests do not validate Tegra graphics interop. No graphics/EGLOutput runtime success is claimed. The Bazel target built with CUDA 13.3; `-benchmark -numbodies=1024 -i=2` and `-compare -numbodies=1024` exited successfully on Ada.

## Upstream notices

Sources, shaders, data and the required `common/` helpers are copied from NVIDIA CUDA Samples. See `LICENSE.NVIDIA` and the notices in individual files. The upstream `tipsy.h` has no individual license header; the upstream repository license is included. The original implementations are retained.

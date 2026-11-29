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

# sharedCtx

This sample demonstrates sharing GPU scheduling resources between two
processes, each with its own CUDA primary context. The first process obtains a
device key before creating a CUDA context and starts a second process. The
second process creates its primary context and exports a share key; the first
process imports that key before initializing its own primary context. Both
processes launch and validate a small increment kernel.

The sample uses the CUDA Safe runtime extensions
`cudaSafeExQueryDeviceKey`, `cudaSafeExSharedDeviceCtxKeyExport`, and
`cudaSafeExSharedDeviceCtxKeyImport`. These calls are valid only in the CUDA
Initialization state and require the CUDA Safe toolkit.

## Requirements

- QNX Safety cross-compilation environment (`QNX_HOST`, `QNX_TARGET`, and QNX
  `q++`).
- CUDA Safe toolkit with `targets/aarch64-qnx/include/cuda_runtime_api_safe_ex.h`.
- CUDA Safe `nvcc` configured for the `aarch64-qnx` target.
- SM110 (Thor); the target is compiled as `compute_110` / `sm_110`.

The binary is a QNX target executable. Build it with the Safety SDK and deploy
it to a supported QNX Safety device to run; it cannot be run on the Linux build
host.

## Build with Bazel

Export the toolkit and QNX SDK paths first. `QNX_GCC_VER` must match the
compiler version installed with the QNX SDP; it defaults to `12.2.0`.

```sh
export CUDA_PATH=/usr/local/cuda-XX.X-safe
export QNX_HOST=/path/to/qnx/host
export QNX_TARGET=/path/to/qnx/target
export PATH="$CUDA_PATH/bin:$PATH"

bazel build \
  --action_env=CUDA_PATH \
  --action_env=QNX_HOST \
  --action_env=QNX_TARGET \
  --action_env=QNX_GCC_VER \
  --action_env=PATH \
  //samples/cpp/10_Safety/sharedCtx:sharedCtx_demo_executable
```

`TARGET_FS` is not required by this sample. A standard CUDA toolkit is not
sufficient: the build reports an error if the Safe extension header or QNX
cross-compiler is unavailable.

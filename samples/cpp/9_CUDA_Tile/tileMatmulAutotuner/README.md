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

# tileMatmulAutotuner

The autotuner explores CUDA Tile matrix-multiplication tile sizes and load/store
latency hints. Each candidate is compiled using the selected backend, timed, and
optionally checked against a CPU reference. Both NVRTC and NVCC compilation
paths are retained. The candidate kernel and editable search-space configuration
are located at runtime beside the executable or through Bazel's
`BUILD_WORKSPACE_DIRECTORY` (with a workspace-relative fallback), so
`bazel run` can find both assets without hard-coded checkout paths.

## Build and run

```sh
bazel build --action_env=CUDA_ARCH=89 //samples/cpp/9_CUDA_Tile/tileMatmulAutotuner:tile_matmul_autotuner_demo_executable
bazel run --action_env=CUDA_ARCH=89 //samples/cpp/9_CUDA_Tile/tileMatmulAutotuner:tile_matmul_autotuner_demo_executable -- --backend=nvrtc --validate
bazel run --action_env=CUDA_ARCH=89 //samples/cpp/9_CUDA_Tile/tileMatmulAutotuner:tile_matmul_autotuner_demo_executable -- --backend=nvcc
```

The generated executable is
`bazel-bin/samples/cpp/9_CUDA_Tile/tileMatmulAutotuner/tile_matmul_autotuner_demo`.

Options include `--backend=nvrtc|nvcc`, `--validate`, `--skip-warmup`,
`--warmup=N`, `-i N`, and `--help`. The default problem size is
M=1024, N=4096, K=1024.

Edit `autotuner_search_space.conf` to change candidate tiles and latency hints.
The file is consumed at runtime from the sample source directory and tracked as
a Bazel input, so changes are picked up by the next `bazel run`. The NVRTC
backend requires `libnvrtc` on the dynamic library search path.

## Requirements and target architecture

- CUDA Toolkit 13.3 or later, including `nvcc --enable-tile`, NVRTC, and
  `tileiras`.
- Host compiler with C++20 support and CUDA Driver 580 or later (590 or later
  for the optional driver JIT route).
- The default Bazel target architecture is **SM89**. Override it with
  `--action_env=CUDA_ARCH=90`. The upstream-supported candidate allowlist is `80`, `86`, `87`,
  `89`, `90`, `100`, `103`, `107`, `110`, `120`, and `121`; SM75 is
  intentionally excluded. The selected installed CUDA Toolkit and nvcc must support the chosen architecture. With the local CUDA 13.3.33 toolkit, SM107 cannot be built.

The category applies the `_FORTIFY_SOURCE` workaround required for Tile kernels.

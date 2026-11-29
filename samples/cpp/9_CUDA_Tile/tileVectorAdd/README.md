# tileVectorAdd

This sample demonstrates half-precision vector addition using CUDA Tile C++.
It partitions 8000 elements into 1024-element chunks, uses masked loads and
stores for the final partial chunk, and validates the result on the host.

## Expected output

```text
Success! Vector addition matches expected results.
PASS: tile vector addition matched expected results
```

## Prerequisites

- CUDA Toolkit 13.3 or later
- CUDA Driver 580 or later
- Host compiler with C++20 support
- NVIDIA GPU with compute capability SM80 or newer; SM75 is disallowed

## Bazel build and run

The target uses `nvcc --enable-tile`, C++20, and the GCC
`-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0` workaround. It defaults to SM89
(`-arch=compute_89 -code=sm_89`) for the validated host; use the architecture
override below to select another supported target.

```bash
bazel build --action_env=CUDA_ARCH=89 //samples/cpp/9_CUDA_Tile/tileVectorAdd:tileVectorAdd_demo_executable
bazel run --action_env=CUDA_ARCH=89 //samples/cpp/9_CUDA_Tile/tileVectorAdd:tileVectorAdd_demo_executable
```


## Bazel GPU architecture override

The target defaults to SM89. Select another upstream candidate architecture with:

```bash
bazel build --action_env=CUDA_ARCH=90 //samples/cpp/9_CUDA_Tile/tileVectorAdd:tileVectorAdd_demo_executable
bazel run --action_env=CUDA_ARCH=90 //samples/cpp/9_CUDA_Tile/tileVectorAdd:tileVectorAdd_demo_executable
```

The upstream-supported candidate allowlist is `80`, `86`, `87`, `89`, `90`, `100`, `103`, `107`, `110`, `120`, and `121`; SM75 is excluded. The selected installed CUDA Toolkit and nvcc must support the chosen architecture. With the local CUDA 13.3.33 toolkit, SM107 cannot be built.


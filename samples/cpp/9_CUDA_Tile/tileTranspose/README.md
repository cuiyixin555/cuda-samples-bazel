# tileTranspose

This sample transposes an 800-by-400 float matrix using CUDA Tile C++.
Each block loads a 128-by-256 tile, transposes it locally, and stores it to
the transposed partition. The host validates every output element.

## Expected output

```text
Success! Matrix transpose matches expected results.
PASS: tile matrix transpose matched expected results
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
bazel build --action_env=CUDA_ARCH=89 //samples/cpp/9_CUDA_Tile/tileTranspose:tileTranspose_demo_executable
bazel run --action_env=CUDA_ARCH=89 //samples/cpp/9_CUDA_Tile/tileTranspose:tileTranspose_demo_executable
```


## Bazel GPU architecture override

The target defaults to SM89. Select another upstream candidate architecture with:

```bash
bazel build --action_env=CUDA_ARCH=90 //samples/cpp/9_CUDA_Tile/tileTranspose:tileTranspose_demo_executable
bazel run --action_env=CUDA_ARCH=90 //samples/cpp/9_CUDA_Tile/tileTranspose:tileTranspose_demo_executable
```

The upstream-supported candidate allowlist is `80`, `86`, `87`, `89`, `90`, `100`, `103`, `107`, `110`, `120`, and `121`; SM75 is excluded. The selected installed CUDA Toolkit and nvcc must support the chosen architecture. With the local CUDA 13.3.33 toolkit, SM107 cannot be built.


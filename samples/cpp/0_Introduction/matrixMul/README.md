# matrixMul

This example multiplies matrices using CUDA shared-memory tiles and CUDA events
to measure kernel time. It validates every result against a CPU reference,
including a single-element case, non-aligned rectangular dimensions and the
original sample's default dimensions (320x320 multiplied by 320x640).

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/matrixMul:matrix_mul_demo_executable
./bazel-bin/samples/cpp/0_Introduction/matrixMul/matrix_mul_demo
```

The program exits successfully only if all three cases and CUDA cleanup pass.

# fp16ScalarProduct

Two CUDA kernels compute the same dot product using `half2` arithmetic: one
uses native operators, the other uses half-precision intrinsics. Each performs
a shared-memory block reduction. The host checks every partial sum against a
CPU reference using exactly representable inputs.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.
Devices below compute capability 5.3 are reported as skipped (exit code 77).

```bash
bazel build //samples/cpp/0_Introduction/fp16ScalarProduct:fp16_scalar_product_demo_executable
./bazel-bin/samples/cpp/0_Introduction/fp16ScalarProduct/fp16_scalar_product_demo
```

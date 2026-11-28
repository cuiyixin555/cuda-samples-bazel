# simpleAssert

This example launches 64 threads that assert their global index is less than
60. The device assertion is intentional: the program succeeds only when
`cudaDeviceSynchronize` reports `cudaErrorAssert`.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/simpleAssert:simple_assert_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleAssert/simple_assert_demo
```

The assertion invalidates the process's CUDA context; run this demo in its own
process. Assertion diagnostics are expected, and their order may vary.

# vectorAdd

This sample adds two vectors using CUDA Unified Memory and verifies every GPU
result against a CPU calculation. The default length is 1024; a positive length
may be supplied on the command line.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/vectorAdd:vector_add_demo_executable
./bazel-bin/samples/cpp/0_Introduction/vectorAdd/vector_add_demo
./bazel-bin/samples/cpp/0_Introduction/vectorAdd/vector_add_demo 1000000
sh samples/cpp/0_Introduction/vectorAdd/vector_add_test.sh \
  ./bazel-bin/samples/cpp/0_Introduction/vectorAdd/vector_add_demo
```

The program prints `Test PASSED` and returns zero only if the calculation and
CUDA resource cleanup succeed.

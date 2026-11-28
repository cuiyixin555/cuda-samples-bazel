# simpleZeroCopy

The kernel adds vectors directly through GPU mappings of pinned host memory,
without explicit host-device copies. The default uses `cudaHostAllocMapped`;
`--use_generic_memory` instead registers page-aligned host allocations with
`cudaHostRegisterMapped`. Every result is checked on the CPU.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.
The generic allocation path also requires CUDA host registration support.

```bash
bazel build //samples/cpp/0_Introduction/simpleZeroCopy:simple_zero_copy_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleZeroCopy/simple_zero_copy_demo
./bazel-bin/samples/cpp/0_Introduction/simpleZeroCopy/simple_zero_copy_demo --use_generic_memory
sh samples/cpp/0_Introduction/simpleZeroCopy/simple_zero_copy_test.sh \
  ./bazel-bin/samples/cpp/0_Introduction/simpleZeroCopy/simple_zero_copy_demo
```

Unsupported mapped host memory or host registration is reported as `SKIPPED`
with exit code 77. Other errors and verification failures return a nonzero code.

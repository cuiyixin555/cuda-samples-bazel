# LargeKernelParameter

This sample compares two CUDA 12.1+ kernel-argument paths: a 4 KiB argument
combined with constant-memory data, and a 32,000-byte `__grid_constant__`
argument. Both kernels sum the same deterministic values and are checked before
their launch times are reported. Timing is informational and is not used as a
pass/fail threshold.

```sh
bazel run //samples/cpp/6_Performance/LargeKernelParameter:large_kernel_parameter_demo_executable
```

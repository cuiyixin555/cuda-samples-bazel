# cudaOpenMP

OpenMP workers assign a distinct slice of host data to each CUDA device,
increment its values on that device, and copy the slice back. The host checks
every value after the parallel region.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`), an OpenMP-capable host
compiler and at least one CUDA-capable GPU. No visible devices is reported as
`SKIPPED` with exit code 77.

```bash
bazel build //samples/cpp/0_Introduction/cudaOpenMP:cuda_openmp_demo_executable
./bazel-bin/samples/cpp/0_Introduction/cudaOpenMP/cuda_openmp_demo
```

With one GPU the single-device path runs; multiple devices are needed to
exercise concurrent multi-device work.

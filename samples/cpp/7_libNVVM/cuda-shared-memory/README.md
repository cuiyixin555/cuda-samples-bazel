# cuda-shared-memory

The demo compiles both preserved NVIDIA NVVM IR examples with libNVVM. It
checks the generated PTX contains shared-memory declarations, loads each PTX
module with the CUDA Driver API, and launches the corresponding `foo` kernel.
The external shared-memory kernel is launched with 44 bytes for its 11
32-bit-word allocation.

```sh
bazel run //samples/cpp/7_libNVVM/cuda-shared-memory:cuda_shared_memory_demo_executable
```

The kernels intentionally write only to block-local shared memory; successful
PTX module loading, launch, and synchronization are the runtime checks.

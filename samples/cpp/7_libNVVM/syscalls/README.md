# syscalls

This runnable demo compiles the preserved NVVM IR programs for device-side
`malloc`/`free` and `vprintf`, then loads and launches both generated PTX
kernels through the CUDA Driver API. The `vprintf` kernel prints its supplied
character, integer, floating-point, and device-string arguments.

```sh
bazel run //samples/cpp/7_libNVVM/syscalls:syscalls_demo_executable
```

Optional arguments replace the default `malloc-free.ll` and `vprintf.ll`
inputs, respectively. A CUDA-capable GPU and toolkit with NVVM/libdevice are
required. If the toolkit is not installed under `/usr/local/cuda`, set
`CUDA_HOME` in the environment when running the demo.

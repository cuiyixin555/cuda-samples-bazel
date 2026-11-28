# vectorAddDrv

The Driver API loads a separately compiled PTX module, allocates device
buffers, copies inputs, launches `VecAdd_kernel` and checks every output
against the CPU sum. Unlike the original sample's fatbin, PTX is JIT-compiled
by the driver. The module path is explicit and the default element count is
50,000; device 0 is used.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`), its `lib64/stubs`
driver link library, and a CUDA-capable GPU with a compatible NVIDIA driver.
The actual driver library (`libcuda.so.1`) must be available to the runtime
linker; do not put the toolkit stub directory on `LD_LIBRARY_PATH`. The GPU
must support the architecture targeted by the installed `nvcc` default.

```bash
bazel build //samples/cpp/0_Introduction/vectorAddDrv:vector_add_drv_demo_executable
dir=./bazel-bin/samples/cpp/0_Introduction/vectorAddDrv
"$dir/vector_add_drv_demo" "$dir/vector_add_drv.ptx" 50000
sh samples/cpp/0_Introduction/vectorAddDrv/vector_add_drv_test.sh \
  "$dir/vector_add_drv_demo" "$dir/vector_add_drv.ptx"
```

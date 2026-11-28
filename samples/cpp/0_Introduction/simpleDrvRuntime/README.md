# simpleDrvRuntime

This example mixes the CUDA Driver and Runtime APIs in one context. It loads a
PTX module through the Driver API, allocates pinned host and device buffers
through the Runtime API, then uses a nonblocking Runtime stream for both
asynchronous copies and the Driver API kernel launch. All 50,000 results are
checked against the CPU sum.

Unlike the original sample, the module is PTX rather than a fatbin, its path
is explicit, and device 0 is used. Requires Bazel 9+, the CUDA Toolkit (`nvcc`
on `PATH`), its `lib64/stubs` driver link library, and a CUDA-capable GPU with
a compatible NVIDIA driver. The actual driver library (`libcuda.so.1`) must
be available to the runtime linker; do not put the toolkit stub directory on
`LD_LIBRARY_PATH`. The GPU must support the architecture targeted by the
installed `nvcc` default.

```bash
bazel build //samples/cpp/0_Introduction/simpleDrvRuntime:simple_drv_runtime_demo_executable
dir=./bazel-bin/samples/cpp/0_Introduction/simpleDrvRuntime
"$dir/simple_drv_runtime_demo" "$dir/simple_drv_runtime.ptx"
sh samples/cpp/0_Introduction/simpleDrvRuntime/simple_drv_runtime_test.sh \
  "$dir/simple_drv_runtime_demo" "$dir/simple_drv_runtime.ptx"
```

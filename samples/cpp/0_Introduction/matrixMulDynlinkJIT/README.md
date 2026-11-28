# matrixMulDynlinkJIT

The program dynamically loads `libcuda.so.1` with `dlopen` and resolves the
Driver API functions. It JIT-compiles a PTX module in memory with
`cuModuleLoadDataEx`, prints the JIT log, runs a shared-memory tiled matrix
multiplication and checks every output against the CPU.

Unlike the original embedded PTX, this PTX is generated at build time and
its path is explicit. Device 0 is used. Requires Linux, Bazel 9+, CUDA Toolkit
(`nvcc` on `PATH`) and a compatible GPU and NVIDIA driver. The runtime linker
must find the real `libcuda.so.1`.

```bash
bazel build //samples/cpp/0_Introduction/matrixMulDynlinkJIT:matrix_mul_dynlink_jit_demo_executable
dir=./bazel-bin/samples/cpp/0_Introduction/matrixMulDynlinkJIT
"$dir/matrix_mul_dynlink_jit_demo" "$dir/matrix_mul_dynlink_jit.ptx"
sh samples/cpp/0_Introduction/matrixMulDynlinkJIT/matrix_mul_dynlink_jit_test.sh \
  "$dir/matrix_mul_dynlink_jit_demo" "$dir/matrix_mul_dynlink_jit.ptx"
```

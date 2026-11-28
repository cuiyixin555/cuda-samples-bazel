# matrixMulDrv

The Driver API loads a PTX module and selects an 8, 16 or 32 element tile
using the occupancy API, as in the original sample. It multiplies matrices
using shared-memory tiles and checks every output against a CPU calculation.
The inputs are nonconstant, unlike the original sample's constant matrices.

The module is PTX rather than a fatbin, its path is explicit, and device 0 is
used. Requires Bazel 9+, CUDA Toolkit (`nvcc` on `PATH`), its `lib64/stubs`
driver link library and a compatible GPU and NVIDIA driver. The runtime
linker must find the real `libcuda.so.1`; do not put the stub directory on
`LD_LIBRARY_PATH`.

```bash
bazel build //samples/cpp/0_Introduction/matrixMulDrv:matrix_mul_drv_demo_executable
dir=./bazel-bin/samples/cpp/0_Introduction/matrixMulDrv
"$dir/matrix_mul_drv_demo" "$dir/matrix_mul_drv.ptx"
sh samples/cpp/0_Introduction/matrixMulDrv/matrix_mul_drv_test.sh \
  "$dir/matrix_mul_drv_demo" "$dir/matrix_mul_drv.ptx"
```

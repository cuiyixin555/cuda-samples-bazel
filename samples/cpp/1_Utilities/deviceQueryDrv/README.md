# deviceQueryDrv

Enumerates CUDA devices using the CUDA Driver API and reports driver version,
compute capability, memory/texture limits, execution features, PCI location,
compute mode and directed peer-access support. Every Driver API call is
checked, and absence of CUDA devices is reported as a failure.

The original CUDA Samples helper headers are replaced with local checked
Driver API calls. Requires Bazel 9+, CUDA Toolkit (`nvcc` on `PATH`), the
Toolkit driver link stub, a compatible NVIDIA driver and at least one usable
CUDA device. At runtime the dynamic loader must resolve the real
`libcuda.so.1`; do not add `lib64/stubs` to `LD_LIBRARY_PATH`.

```bash
bazel build //samples/cpp/1_Utilities/deviceQueryDrv:device_query_drv_demo_executable
./bazel-bin/samples/cpp/1_Utilities/deviceQueryDrv/device_query_drv_demo
```

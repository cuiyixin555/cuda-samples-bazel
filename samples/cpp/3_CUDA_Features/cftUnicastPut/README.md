# cftUnicastPut

The upstream sample uses CUDA Compute Fabric Transport logical endpoints to
exchange payloads between Blackwell-or-newer NVLink GPUs. Its CMake target also
requires MPI, CUDA 13.4+, and configured IMEX fabric support. This Bazel target
deliberately has **no MPI or other host transport dependency**: it builds a
capability gate, returns the standard skip code **77** when the multi-GPU,
architecture, toolkit, or fabric prerequisites are absent, and never reports
PASS without performing/checking a transfer.

```sh
bazel build --symlink_prefix=/ //samples/cpp/3_CUDA_Features/cftUnicastPut:cftUnicastPut_demo_executable
bazel-bin/samples/cpp/3_CUDA_Features/cftUnicastPut/cftUnicastPut_demo
```

In this CUDA 13.3 one-GPU environment the runtime skip is due to the absent
second GPU (and the toolkit predates the required CFT PTX/API). If all hardware
requirements are present, this target fails explicitly rather than claiming
success: the upstream MPI endpoint-handle exchange/put implementation is not
ported here yet. The derived CUDA source retains NVIDIA's BSD license.

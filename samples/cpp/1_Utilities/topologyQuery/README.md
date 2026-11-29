# topologyQuery

Queries every directed GPU-to-GPU pair for peer access, peer performance rank
and native atomic support, then reports native GPU-to-host atomic support for
each device. On a single-GPU system it still reports the GPU-to-CPU capability.
Every CUDA API error and the absence of CUDA devices is treated as a failure.

The implementation uses only the CUDA Runtime API and does not rely on the
original CUDA Samples helper headers. Requires Bazel 9+, CUDA Toolkit
(`nvcc` on `PATH`) and at least one usable CUDA device.

```bash
bazel build //samples/cpp/1_Utilities/topologyQuery:topology_query_demo_executable
./bazel-bin/samples/cpp/1_Utilities/topologyQuery/topology_query_demo
```

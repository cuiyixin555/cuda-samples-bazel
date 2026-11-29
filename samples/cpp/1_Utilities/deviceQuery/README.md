# deviceQuery

Enumerates CUDA devices through the Runtime API and reports runtime/driver
versions, compute capability, memory and texture limits, execution features,
PCI location, compute mode and directed peer-access support. CUDA API errors
and a system with no CUDA-capable device are reported as failures rather than
printing a false PASS.

The original helper-header dependency is replaced with local checked API
calls, and the peer-device list is sized from the detected device count.
Requires Bazel 9+, CUDA Toolkit (`nvcc` on `PATH`) and at least one usable
CUDA device.

```bash
bazel build //samples/cpp/1_Utilities/deviceQuery:device_query_demo_executable
./bazel-bin/samples/cpp/1_Utilities/deviceQuery/device_query_demo
```

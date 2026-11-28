# simpleStreams

The same vector is squared first in one stream and then across four
nonblocking streams using pinned host memory and asynchronous copies. CUDA
events bracket all work, including dependencies on every worker stream. Each
run verifies every result, including an uneven final chunk.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.
Concurrent execution and speedup depend on the device.

```bash
bazel build //samples/cpp/0_Introduction/simpleStreams:simple_streams_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleStreams/simple_streams_demo
```

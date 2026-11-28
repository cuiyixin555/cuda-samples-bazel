# simpleAttributes

A CUDA stream access-policy window marks one input buffer as persisting in L2.
A kernel reads that buffer and a second streaming buffer; every per-thread
result is checked against a CPU reference. The prior L2 cache limit is restored
after the stream finishes.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU
with persisting L2 cache support. Unsupported devices report `SKIPPED` and exit
with code 77.

```bash
bazel build //samples/cpp/0_Introduction/simpleAttributes:simple_attributes_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleAttributes/simple_attributes_demo
```

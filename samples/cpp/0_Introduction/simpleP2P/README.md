# simpleP2P

Finds a mutually accessible pair of UVA GPUs, enables peer access in both
directions, copies data back and forth using `cudaMemcpyDefault`, and runs
kernels on each GPU that read the other GPU's buffer. Every result is checked.

The sample uses a smaller, uneven buffer and ten copies instead of the
original benchmark's 100; it does not report bandwidth. It exits 77 with a
`SKIP` message when two mutually accessible UVA devices are unavailable.
Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and two compatible GPUs.

```bash
bazel build //samples/cpp/0_Introduction/simpleP2P:simple_p2p_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleP2P/simple_p2p_demo
```

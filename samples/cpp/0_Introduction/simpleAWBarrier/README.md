# simpleAWBarrier

A cooperative CUDA kernel computes a dot product using block-scoped
`cuda::barrier` arrive/wait synchronization and grid-wide cooperative
synchronization, then normalizes both input vectors by the square root of the
dot product. The host checks both complete vectors against a CPU reference.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`), an SM 7.0+ GPU and
cooperative launch support. Unsupported devices report `SKIPPED` and exit 77.

```bash
bazel build //samples/cpp/0_Introduction/simpleAWBarrier:simple_aw_barrier_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleAWBarrier/simple_aw_barrier_demo
```

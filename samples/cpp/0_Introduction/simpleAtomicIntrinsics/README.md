# simpleAtomicIntrinsics

Contending threads update ten slots using add, maximum and compare-and-swap.
Each operation is run non-atomically and using CUDA intrinsics,
`cuda::std::atomic_ref` and `cuda::atomic_ref`. CUDA events time each run.
All atomic results are checked exactly against a CPU-computed reference.
Non-atomic results are shown for comparison but are intentionally racy and are
not assumed to differ on every execution.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/simpleAtomicIntrinsics:simple_atomic_intrinsics_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleAtomicIntrinsics/simple_atomic_intrinsics_demo
```

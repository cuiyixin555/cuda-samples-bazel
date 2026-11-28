# systemWideAtomics

CPU and GPU use system-scope atomics on one managed-memory buffer, exercising
add, exchange, min/max, increment/decrement, compare-and-swap and bitwise
operations. Results are checked against deterministic references where
possible; exchange and compare-and-swap are checked as valid thread IDs.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and an SM 6.0+ GPU with
managed memory. Unsupported devices report `SKIPPED` and exit 77. When
concurrent managed access is unavailable, the CPU waits for GPU completion
before its updates; concurrent CPU/GPU behavior is not tested in that case.

```bash
bazel build //samples/cpp/0_Introduction/systemWideAtomics:system_wide_atomics_demo_executable
./bazel-bin/samples/cpp/0_Introduction/systemWideAtomics/system_wide_atomics_demo
```

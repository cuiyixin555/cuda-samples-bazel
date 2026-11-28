# simpleMultiGPU

The input is partitioned across CUDA devices. Each device uses its own stream
for an asynchronous copy, CUB block reductions and a copy of partial sums back
to pinned host memory. The host validates every device's sum against its CPU
reference.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and at least two
CUDA-capable GPUs. Fewer devices result in `SKIPPED` and exit code 77.

```bash
bazel build //samples/cpp/0_Introduction/simpleMultiGPU:simple_multi_gpu_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleMultiGPU/simple_multi_gpu_demo
```

For diagnostics on a machine with one GPU, `--allow-single-gpu` exercises the
same per-device reduction path; it does not validate multi-GPU concurrency.

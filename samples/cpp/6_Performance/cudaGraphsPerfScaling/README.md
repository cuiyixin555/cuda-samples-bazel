# cudaGraphsPerfScaling

This headless benchmark captures graphs containing 1, 4, 16, 64, and 256
increment kernels. It reports capture, instantiation, and replay latency and
verifies that every replay executes the expected number of graph nodes. Timing
is informational. The upstream NVTX annotations and busy-stream timeout
experiments are omitted to keep the workload deterministic and portable.

```sh
bazel run //samples/cpp/6_Performance/cudaGraphsPerfScaling:cuda_graphs_perf_scaling_demo_executable
```

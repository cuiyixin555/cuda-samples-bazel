# warpAggregatedAtomicsCG

Uses Cooperative Groups to aggregate atomics within active warp subsets:
positive-value filtering, labeled-partition bucket counters, and per-bucket
maximum reductions. A CPU reference checks the output values, counts, and
maxima before printing `Result = PASS`.

```sh
bazel build --symlink_prefix=/ //samples/cpp/3_CUDA_Features/warpAggregatedAtomicsCG:warpAggregatedAtomicsCG_demo_executable
bazel-bin/samples/cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG_demo
```

Based on NVIDIA's sample; the CUDA implementation retains its complete BSD
license. Cooperative-group labeled partition and reduce are used on SM 7.0+;
older targets use atomic fallbacks.

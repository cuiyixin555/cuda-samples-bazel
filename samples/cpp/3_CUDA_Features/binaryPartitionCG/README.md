# binaryPartitionCG

Splits each active warp into odd/even Cooperative Groups with `binary_partition`,
reduces each subgroup, and combines subgroup counts/sums with global atomics.
The host computes an independent reference and prints `Result = PASS` only when
all three GPU results match.

```sh
bazel build --symlink_prefix=/ //samples/cpp/3_CUDA_Features/binaryPartitionCG:binaryPartitionCG_demo_executable
bazel-bin/samples/cpp/3_CUDA_Features/binaryPartitionCG/binaryPartitionCG_demo
```

Based on NVIDIA CUDA Samples `binaryPartitionCG`; CUDA implementation retains its
complete BSD-3-Clause notice. Host wrapper and build files are MIT licensed.

# transpose

The demo compares a copy baseline and four transpose kernels: naive global
stores, shared-memory coalescing, padded shared-memory tiles to avoid bank
conflicts, and diagonal block ordering. Each kernel transforms a 256×256
synthetic matrix, checks every element against a CPU reference, then reports
informational launch timing and effective bandwidth.

```sh
bazel run //samples/cpp/6_Performance/transpose:transpose_demo_executable
```

# radixSortThrust

## Description
Uses Thrust device vectors and `sort_by_key` to verify a deterministic key/value radix sort.

## Build and run
```sh
bazel build --symlink_prefix=/ //samples/cpp/2_Concepts_and_Techniques/radixSortThrust:*_demo_executable
bazel-bin/samples/cpp/2_Concepts_and_Techniques/radixSortThrust/radixSortThrust_demo
```
The original element-count, key-bits, float-key, iterations, and quiet-mode options are omitted.

# streamOrderedAllocation

Demonstrates CUDA stream-ordered allocation with `cudaMallocAsync`,
`cudaFreeAsync`, and memory-pool release-threshold configuration.

## Exit 77

The program returns exit 77 when no CUDA device supports memory pools.

## Build and run

```bash
bazel build //samples/cpp/2_Concepts_and_Techniques/streamOrderedAllocation:streamOrderedAllocation_demo_executable
./bazel-bin/samples/cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation_demo
```

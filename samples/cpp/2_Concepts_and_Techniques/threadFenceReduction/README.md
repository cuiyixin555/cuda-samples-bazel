# threadFenceReduction

Demonstrates single-pass reduction using `__threadfence`, atomic block retirement,
and a final block that combines all partial sums.

```bash
bazel build //samples/cpp/2_Concepts_and_Techniques/threadFenceReduction:thread_fence_reduction_demo_executable
./bazel-bin/samples/cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_demo
```

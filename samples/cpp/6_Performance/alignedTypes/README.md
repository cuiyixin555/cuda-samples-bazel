# alignedTypes

This sample copies deterministic arrays of scalar and aggregate types on the
GPU. It compares naturally aligned and explicitly aligned 4-, 8-, and 16-byte
structures and validates every copied byte, including initialized padding.
Reported bandwidth is informational only.

```sh
bazel run //samples/cpp/6_Performance/alignedTypes:aligned_types_demo_executable
```

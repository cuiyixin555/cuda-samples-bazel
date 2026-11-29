# scan

Demonstrates an exclusive parallel prefix sum. Each block performs an inclusive
shared-memory scan, block sums are combined on the CPU, and offsets are added
to every block on the GPU.

```bash
bazel build //samples/cpp/2_Concepts_and_Techniques/scan:scan_demo_executable
./bazel-bin/samples/cpp/2_Concepts_and_Techniques/scan/scan_demo
```

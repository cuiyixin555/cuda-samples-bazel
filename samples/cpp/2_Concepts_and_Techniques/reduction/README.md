# reduction

Demonstrates parallel sum reduction with shared memory and warp shuffle
intrinsics, followed by a CPU final sum of per-block partial results.

Build and run:

```bash
bazel build //samples/cpp/2_Concepts_and_Techniques/reduction:reduction_demo_executable
./bazel-bin/samples/cpp/2_Concepts_and_Techniques/reduction/reduction_demo
```

The program prints `Result = PASS` and exits zero on GPU/CPU agreement.

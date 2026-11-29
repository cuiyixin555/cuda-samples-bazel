# eigenvalues

Computes eigenvalues of a symmetric tridiagonal matrix with a CUDA bisection
kernel. The deterministic test matrix has diagonal 2 and off-diagonal -1, so
its eigenvalues are independently known in closed form and all 128 results are
checked for accuracy and strict ordering.

The original sample's parallel bisection and Gershgorin approach is retained
in spirit but the large helper-based command-line/reference-data framework is
replaced by a focused test on a reproducible tridiagonal matrix. Requires
Bazel 9+, CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/2_Concepts_and_Techniques/eigenvalues:eigenvalues_demo_executable
./bazel-bin/samples/cpp/2_Concepts_and_Techniques/eigenvalues/eigenvalues_demo
```

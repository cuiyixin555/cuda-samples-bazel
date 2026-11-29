# Conjugate Gradient with CUDA Graphs

This adapted sample solves a deterministic symmetric positive-definite
tridiagonal system with conjugate gradients. It uses cuSPARSE CSR SpMV and
cuBLAS dot/AXPY operations, captures one iteration in a CUDA Graph, replays it,
and compares the solution with an independent CPU solver.

The reduced matrix size keeps the sample suitable for a quick test. The Bazel
target is compiled for SM 7.5 or newer and links against cuBLAS and cuSPARSE.

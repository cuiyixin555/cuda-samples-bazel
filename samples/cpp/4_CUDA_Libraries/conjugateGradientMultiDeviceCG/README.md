# Multi-Device Cooperative Conjugate Gradient

This sample adapts the upstream Unified Memory / Multi-Device Cooperative
Groups solver to a fixed, reproducible SPD tridiagonal system. Multiple
cooperative CUDA devices jointly distribute matrix-vector and vector-update
work, using multi-grid synchronization for CG reductions. It validates against
a CPU reference. Fewer than two usable devices produces an explicit SKIP (77);
a single-device fallback is intentionally not used.

Both participating GPUs must support cooperative launch, peer access, and the
same compute capability. The Bazel target is compiled for SM 7.5 or newer.

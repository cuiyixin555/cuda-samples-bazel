# Multi-Block Cooperative Conjugate Gradient

This deterministic conjugate-gradient example uses Unified Memory and a
cooperative multi-block kernel. Grid-wide barriers coordinate sparse
tridiagonal matrix-vector products and reduction-backed CG updates. The final
solution is checked against an independent CPU reference. A GPU without cooperative-launch support reports SKIP (77). The Bazel target is
compiled for SM 7.5 or newer.

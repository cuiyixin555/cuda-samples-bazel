# TF32 Tensor Core GEMM

This example feeds FP32 matrices to CUDA's TF32 WMMA fragments, explicitly
rounds fragment values to TF32, accumulates in FP32, and verifies all results
against a CPU reference. Inputs are chosen to be exactly representable so the
comparison isolates the matrix-operation path. It omits the upstream large
benchmark, shared-memory/async-copy variants, and timing controls. Requires
SM 8.0+.

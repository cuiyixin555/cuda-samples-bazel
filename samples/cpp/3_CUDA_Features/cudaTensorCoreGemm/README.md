# FP16 Tensor Core GEMM

This compact example uses CUDA WMMA to multiply FP16 input matrices and
accumulate their products in FP32, then checks the result against a CPU
reference computed from the represented half values. It demonstrates the
original sample's WMMA/Tensor Core operation without its large throughput
benchmark, shared-memory staging, or tuning controls. This build targets SM
7.5+.

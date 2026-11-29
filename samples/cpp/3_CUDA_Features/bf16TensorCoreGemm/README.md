# bfloat16 Tensor Core GEMM

This focused demo multiplies small bfloat16 matrices with CUDA WMMA, accumulates
in FP32, and compares every GPU result against a host reference using the
quantized input values. It retains the sample's bfloat16/Tensor Core concept,
but omits its large benchmark matrices, shared-memory tiling, async copies, and
kernel-selection options. Requires an Ampere-or-newer GPU (SM 8.0+).

# FP64 Tensor Core GEMM

This small CUDA WMMA demo performs double-precision matrix multiplication using
the FP64 accumulator/input fragments and checks each result against a CPU
reference. It preserves the double-precision MMA concept while omitting the
upstream benchmark-sized matrices, cooperative-group copy paths, and kernel
selection. Requires a device/compiler with SM 8.0+ FP64 WMMA support; exit 77
indicates that the required GPU capability is unavailable.

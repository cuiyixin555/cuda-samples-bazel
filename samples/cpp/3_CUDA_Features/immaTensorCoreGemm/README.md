# Integer Tensor Core GEMM

This focused CUDA WMMA example multiplies unsigned 8-bit matrices, accumulates
exactly in signed 32-bit integers, and compares the entire output to a CPU
reference. It demonstrates the integer MMA path from the original sample while
omitting large benchmark dimensions, shared-memory staging, and tunable
implementations. This build targets SM 7.5+.

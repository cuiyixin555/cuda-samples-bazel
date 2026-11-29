# Simple Print through Device-launched Kernels

The host starts one CUDA block. That block prints a record and recursively launches two child blocks until the selected depth is reached. The output shows each block's parent; an atomic counter is checked against the exact expected tree size so missing child launches fail the run.

Pass `depth=1` through `depth=8` to change the recursion depth (default 3). The sample requires a device with compute capability 3.5 or newer. Bazel enables relocatable device code and links `cudadevrt`, which provides support for launching kernels from GPU code.

Build with `bazel build //samples/cpp/3_CUDA_Features/cdpSimplePrint:cdpSimplePrint_demo_executable`; run `bazel-bin/samples/cpp/3_CUDA_Features/cdpSimplePrint/cdpSimplePrint_demo`.

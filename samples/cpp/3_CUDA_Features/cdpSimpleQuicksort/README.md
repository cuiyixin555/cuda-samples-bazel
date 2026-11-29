# Simple Quicksort with CUDA Dynamic Parallelism

The host seeds an array containing duplicates and launches a device-side quicksort. A partition kernel recursively launches child kernels for disjoint ranges; insertion sort handles short ranges, while a heap-sort fallback bounds pathological recursion. The copied-back result is compared element-for-element with `std::sort`.

The demo requires a CUDA device with compute capability 3.5 or later. Its build uses relocatable device code (`-rdc=true`) and links the CUDA device runtime (`cudadevrt`) so device-launched kernels are resolved.

Build with `bazel build //samples/cpp/3_CUDA_Features/cdpSimpleQuicksort:cdpSimpleQuicksort_demo_executable`; run `bazel-bin/samples/cpp/3_CUDA_Features/cdpSimpleQuicksort/cdpSimpleQuicksort_demo`.

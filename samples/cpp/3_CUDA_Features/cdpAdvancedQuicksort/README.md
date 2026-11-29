# Advanced Quicksort with CUDA Dynamic Parallelism

This variant uses median-of-three pivots and a three-way partition, which collapses equal keys into one partition instead of repeatedly recursing over duplicates. Device-launched children sort the remaining disjoint ranges. Small ranges use insertion sort, and a depth limit switches to heap sort. The host checks the complete result against a CPU `std::sort` reference.

The fixed, duplicate-heavy input makes the validation deterministic. A working CUDA device with compute capability 3.5 or newer is required. Bazel compiles relocatable device code and links `cudadevrt` for nested kernel launches.

Build with `bazel build //samples/cpp/3_CUDA_Features/cdpAdvancedQuicksort:cdpAdvancedQuicksort_demo_executable`; run `bazel-bin/samples/cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort_demo`.

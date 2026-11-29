# graphMemoryFootprint

Uses sequential graph allocation/free nodes to reuse one virtual address,
queries the CUDA graph-memory footprint, and validates the copied GPU output.

Build and run with `bazel run //samples/cpp/3_CUDA_Features/graphMemoryFootprint:graphMemoryFootprint_demo_executable`.

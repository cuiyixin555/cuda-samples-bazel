# simpleCudaGraphs

Runs the same sequence of GPU operations using both explicit CUDA graph nodes
and stream capture. Both graph results are compared with the CPU reference.

Build and run with `bazel run //samples/cpp/3_CUDA_Features/simpleCudaGraphs:simpleCudaGraphs_demo_executable`.

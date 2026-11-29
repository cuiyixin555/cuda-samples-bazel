# jacobiCudaGraphs

Uses both `cudaGraphExecKernelNodeSetParams` and `cudaGraphExecUpdate` to update
an instantiated Jacobi graph while alternating ping-pong buffers. Each result
is compared with a CPU implementation of the same linear system.

Build and run with `bazel run //samples/cpp/3_CUDA_Features/jacobiCudaGraphs:jacobiCudaGraphs_demo_executable`.

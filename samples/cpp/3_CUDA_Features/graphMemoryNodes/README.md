# graphMemoryNodes

Builds a CUDA graph explicitly with graph memory allocation/free nodes and
kernel and copy nodes. The graph computes a negated square of each input and
the host verifies the captured output against a CPU result.

Build and run with `bazel run //samples/cpp/3_CUDA_Features/graphMemoryNodes:graphMemoryNodes_demo_executable`.

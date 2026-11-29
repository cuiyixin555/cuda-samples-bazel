# PTX runtime JIT

The sample passes PTX text to the CUDA Driver linker at runtime, loads the
generated module, and launches its kernel through the Driver API. Runtime
allocation and copy calls are used around the driver launch to demonstrate
interoperability. The output is checked against the thread indices.

Build and run with `bazel run //samples/cpp/3_CUDA_Features/ptxjit:ptxjit_demo_executable`.

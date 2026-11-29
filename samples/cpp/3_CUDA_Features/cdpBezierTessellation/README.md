# Adaptive Bezier Tessellation with CUDA Dynamic Parallelism

A parent kernel measures the control-point deviation of each quadratic Bezier curve and chooses a bounded number of segments. It then launches a child grid for that curve, which evaluates its vertices in parallel. The host checks each generated vertex against the quadratic curve equation and confirms both the adaptive segment count and endpoints.

The test uses 128 deterministic curves and requires a CUDA device with compute capability 3.5 or later. Kernel launches from device code require relocatable device code (`-rdc=true`) and the CUDA device runtime (`cudadevrt`), both enabled in the Bazel build.

Build with `bazel build //samples/cpp/3_CUDA_Features/cdpBezierTessellation:cdpBezierTessellation_demo_executable`; run `bazel-bin/samples/cpp/3_CUDA_Features/cdpBezierTessellation/cdpBezierTessellation_demo`.

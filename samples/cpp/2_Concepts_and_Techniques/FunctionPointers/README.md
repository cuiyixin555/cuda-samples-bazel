# FunctionPointers

Demonstrates CUDA device function pointers with Sobel and box neighborhood filters on synthetic monochrome data. The original OpenGL interactive rendering is omitted; this Bazel demo performs GPU computation and validates against a CPU Sobel reference.

Run:
`bazel run //samples/cpp/2_Concepts_and_Techniques/FunctionPointers:function_pointers_demo_executable`

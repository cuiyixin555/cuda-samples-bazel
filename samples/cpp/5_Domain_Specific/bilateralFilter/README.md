# bilateralFilter

Apply a radius-2 grayscale bilateral filter to synthetic data using spatial and range Gaussian weights. The GPU output is compared with an independent host implementation.

The original interactive OpenGL display and RGBA texture setup are omitted.

Build and run with `bazel run //samples/cpp/5_Domain_Specific/bilateralFilter:bilateral_filter_demo_executable`.

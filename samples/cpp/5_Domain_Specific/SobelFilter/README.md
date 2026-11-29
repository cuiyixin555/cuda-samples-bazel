# SobelFilter

Apply the 3×3 Sobel operator to a synthetic 8-bit grayscale image. The magnitude is the clamped sum of absolute horizontal and vertical gradients; borders are zero. Output is compared exactly with a CPU implementation.

The original interactive OpenGL display is omitted.

Build and run with `bazel run //samples/cpp/5_Domain_Specific/SobelFilter:sobel_filter_demo_executable`.

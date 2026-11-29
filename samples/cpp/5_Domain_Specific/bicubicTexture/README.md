# bicubicTexture

Resize a synthetic floating-point image with the cubic B-spline basis used by the CUDA texture sample. The four-by-four support is clamped at image borders and validated against a CPU interpolation reference.

This headless version computes the interpolation directly rather than creating texture objects or an OpenGL interop display.

Build and run with `bazel run //samples/cpp/5_Domain_Specific/bicubicTexture:bicubic_texture_demo_executable`.

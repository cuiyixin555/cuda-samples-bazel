# stereoDisparity

Estimate grayscale disparity by searching a compact range of horizontal shifts and minimizing 3×3 sum-of-absolute-differences costs. Validate every pixel against the CPU reference and verify the known synthetic shift in the interior.

The demo uses a scalar SAD implementation rather than the upstream SIMD-intrinsic path and requires no image assets.

Build and run with `bazel run //samples/cpp/5_Domain_Specific/stereoDisparity:stereo_disparity_demo_executable`.

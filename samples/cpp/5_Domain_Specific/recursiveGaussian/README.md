# recursiveGaussian

Apply separable order-zero Deriche recursive Gaussian passes to a synthetic grayscale image, with clamped edge initialization. Validate against a host implementation of the recurrence.

One thread processes each row or column; the demo avoids the original OpenGL rendering path.

Build and run with `bazel run //samples/cpp/5_Domain_Specific/recursiveGaussian:recursive_gaussian_demo_executable`.

# fastWalshTransform

Compute an unnormalized, naturally ordered Walsh–Hadamard transform using iterative CUDA butterflies. Validate against a direct CPU transform on a synthetic 256-element vector.

The large input and dyadic-convolution workflow of the upstream sample are intentionally reduced to a headless single vector.

Build and run with `bazel run //samples/cpp/5_Domain_Specific/fastWalshTransform:fast_walsh_transform_demo_executable`.

# dwtHaar1D

Compute five levels of orthonormal Haar approximation/detail coefficients for a power-of-two signal. Each stage keeps the approximation coefficients at the front and detail coefficients in hierarchical order; compare with a CPU decomposition.

The demo generates a deterministic synthetic signal instead of loading sample data.

Build and run with `bazel run //samples/cpp/5_Domain_Specific/dwtHaar1D:dwt_haar_1d_demo_executable`.

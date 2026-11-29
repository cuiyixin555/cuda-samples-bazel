# Line of Sight

Computes visibility along a ray over a deterministic height field. CUDA samples
the field through a texture, calculates view angles, and uses a Thrust
inclusive maximum scan to identify visible points. The resulting visibility
array is checked against a CPU implementation. A missing CUDA device produces
a clear `SKIP` and exit code 77.

Build and run with
`bazel run //samples/cpp/4_CUDA_Libraries/lineOfSight:lineOfSight_demo_executable`.

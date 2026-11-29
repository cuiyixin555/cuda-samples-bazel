# postProcessGL

Runs the upstream-style disc convolution and highlight enhancement on a
synthetic RGB image and compares every channel with a CPU reference, including
clamped edges. OpenGL rendering and CUDA/OpenGL sharing are omitted; no
display or image assets are needed.

Requires CUDA. A missing CUDA device returns SKIP (77); computation or
validation errors return failure.

Build: `bazel build //samples/cpp/5_Domain_Specific/postProcessGL:postProcessGL_demo_executable`

Run: `bazel run //samples/cpp/5_Domain_Specific/postProcessGL:postProcessGL_demo_executable`

# simpleTexture3D

Loads NVIDIA's 32x32x32 Bucky volume, creates a CUDA 3D texture and renders
slices into a CUDA-registered OpenGL pixel buffer displayed in a GLX window.
Space toggles animation, `+`/`-` adjust the slice, `f` toggles linear/point
filtering and Escape or window close exits.

`--kernel-test` checks every pixel for two linear-filtered slices and one
point-filtered slice against a CPU reference (tolerance: two byte values).
`--self-test` tests the real GL PBO and renders one frame. A missing display
or a context with no interoperable CUDA device exits 77; other CUDA errors are
reported as failures. Run from the repository root or
specify `--volume file` for a 32x32x32 raw unsigned-byte volume.

This Linux implementation uses GLX rather than GLUT; it does not implement the
original reference-bin `-file` option. The supplied Bucky volume is from
NVIDIA's CUDA Samples; see [`data/LICENSE`](data/LICENSE).

Requires Bazel 9+, CUDA Toolkit (`nvcc` on `PATH`), X11/OpenGL headers and
libraries, and an NVIDIA GPU with a CUDA-compatible OpenGL context.

```bash
bazel build //samples/cpp/0_Introduction/simpleTexture3D:simple_texture3d_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleTexture3D/simple_texture3d_demo --kernel-test
./bazel-bin/samples/cpp/0_Introduction/simpleTexture3D/simple_texture3d_demo --self-test
./bazel-bin/samples/cpp/0_Introduction/simpleTexture3D/simple_texture3d_demo
```

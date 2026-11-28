# simpleCUDA2GL

Creates an X11/GLX window and CUDA-registered OpenGL pixel buffer. CUDA writes
the original checkerboard pattern into the mapped PBO; OpenGL displays it.
Space toggles the display and Escape or window close exits.

`--kernel-test` checks every CUDA-generated pixel without OpenGL.
`--self-test` additionally maps the real GL PBO, checks it, renders one frame
and exits. An unavailable display or a context with no interoperable CUDA
device exits 77; other CUDA errors are reported as failures.
Unlike the original GLUT example, this uses GLX and `glDrawPixels` rather than
a texture upload, and does not implement reference-image CLI comparison.

Requires Linux, Bazel 9+, CUDA Toolkit (`nvcc` on `PATH`), X11/OpenGL headers
and libraries, and an NVIDIA GPU with a CUDA-compatible OpenGL context.

```bash
bazel build //samples/cpp/0_Introduction/simpleCUDA2GL:simple_cuda2gl_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleCUDA2GL/simple_cuda2gl_demo --kernel-test
./bazel-bin/samples/cpp/0_Introduction/simpleCUDA2GL/simple_cuda2gl_demo --self-test
./bazel-bin/samples/cpp/0_Introduction/simpleCUDA2GL/simple_cuda2gl_demo
```

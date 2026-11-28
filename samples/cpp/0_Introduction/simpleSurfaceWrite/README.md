# simpleSurfaceWrite

A kernel writes a generated image to a CUDA surface. A second kernel rotates
texture coordinates and samples the same array with linear filtering and wrap
addressing. The host checks both zero and nonzero rotations against a bilinear
CPU reference.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/simpleSurfaceWrite:simple_surface_write_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleSurfaceWrite/simple_surface_write_demo
```

The generated input avoids a dependency on external image files; this demo
does not implement the original sample's image-file options.

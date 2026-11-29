# volumeRender — Headless 3D volume ray marcher

This deterministic demonstration ray marches orthographic rays through a small
synthetic 16³ scalar volume. It composites samples front-to-back for a compact
grayscale image and checks the CUDA pixels against a CPU implementation.

```sh
bazel run //samples/cpp/5_Domain_Specific/volumeRender:volume_render_demo_executable
```

The upstream sample uses a 3D texture, transfer-function texture, interactive
view transforms, and OpenGL display. The CPU/GPU check here uses nearest-grid
sampling, a fixed view, and scalar opacity; interactive rendering and texture
objects are omitted.

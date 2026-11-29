# Mandelbrot — Deterministic escape-time calculation

The sample computes escape counts for a 64×48 region of the Mandelbrot set.
Each CUDA thread evaluates one complex coordinate, and the complete integer
image is checked against a CPU implementation.

```sh
bazel run //samples/cpp/5_Domain_Specific/Mandelbrot:mandelbrot_demo_executable
```

The upstream sample supports interactive Mandelbrot/Julia viewing, animated
coloring, double-single precision zooming, and OpenGL interop. This headless
demo uses a fixed region and omits display, animation, and deep-zoom features.

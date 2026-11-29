# volumeFiltering — 3D neighborhood filtering

The demo applies a normalized 3×3×3 box filter to a deterministic 10³ scalar
volume. CUDA writes one filtered voxel per thread; output is validated against
an independently computed CPU reference.

```sh
bazel run //samples/cpp/5_Domain_Specific/volumeFiltering:volume_filtering_demo_executable
```

The upstream sample demonstrates texture-object sampling, surface writes,
multiple filter weights/iterations, and OpenGL display. This self-contained
headless version uses clamped array indexing for a single box-filter pass and
omits interactive visualization.

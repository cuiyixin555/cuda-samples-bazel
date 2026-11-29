# marchingCubes — Headless isosurface extraction workload

This deterministic CUDA workload extracts a synthetic spherical isosurface
from a compact grid. Each cell writes its tetrahedral triangle vertices to a
fixed per-cell segment; vertex counts and coordinates are compared with a CPU
reference.

```sh
bazel run //samples/cpp/5_Domain_Specific/marchingCubes:marching_cubes_demo_executable
```

To keep the example small and headless, cells use a six-tetrahedra decomposition
of each cube rather than the upstream 256-case lookup table and scan/compaction
pipeline. The vertex buffer remains segmented by cell, and the sample omits
graphics interop, supplied volume assets, and the OpenGL viewer.

# FDTD3d — Three-dimensional finite-difference time-domain stencil

This headless demonstration advances a small scalar 3D field with a six-neighbor
finite-difference stencil. A deterministic synthetic field is evolved for three
steps on CUDA and compared element-by-element with a CPU implementation.

Build and run with:

```sh
bazel run //samples/cpp/5_Domain_Specific/FDTD3d:fdtd3d_demo_executable
```

The original sample also includes a wider, radius-four stencil, performance
measurements, device selection, and command-line sizing. This compact example
uses a modest radius-one stencil and omits those benchmarking features.

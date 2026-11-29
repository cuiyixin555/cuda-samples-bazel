# HSOpticalFlow — Headless optical-flow estimation

This compact CUDA implementation computes local least-squares image motion from
a deterministic pair of small synthetic frames. A 3×3 window accumulates the
image-gradient normal equations and solves for horizontal and vertical flow;
both fields are checked against the CPU result.

```sh
bazel run //samples/cpp/5_Domain_Specific/HSOpticalFlow:hs_optical_flow_demo_executable
```

The upstream sample implements a multiscale Horn–Schunck solver with image
pyramids, repeated warping, texture-backed image operations, and image assets.
Those interactive/image-pipeline features are omitted here; this headless
demonstration uses a compact local gradient least-squares estimate instead.

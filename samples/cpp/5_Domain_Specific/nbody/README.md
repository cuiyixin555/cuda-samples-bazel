# nbody — Headless all-pairs gravitational simulation

This sample advances a small deterministic collection of bodies by one
all-pairs gravitational step. Each CUDA thread computes one body's softened
acceleration, then updates its velocity and position. The resulting position
and velocity vectors are checked against the CPU reference.

```sh
bazel run //samples/cpp/5_Domain_Specific/nbody:nbody_demo_executable
```

The upstream sample includes interactive particle rendering, configurable large
body counts, performance modes, and multi-GPU peer transfers. This compact
headless example uses 48 bodies and omits rendering, benchmarking, and
multi-device execution.

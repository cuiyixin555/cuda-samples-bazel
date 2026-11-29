# particles

This headless CUDA port advances particles under gravity, damping, and
reflecting simulation-box boundaries, then computes each particle's uniform
grid cell hash. A CPU reference validates the GPU positions, velocities, and
cell hashes. The original OpenGL renderer, CUDA-GL interop, and inter-particle
collision solver are not included.

Requires Bazel 9+, CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable device.
An unavailable CUDA device is reported with exit code 77.

```bash
bazel build //samples/cpp/2_Concepts_and_Techniques/particles:particles_demo_executable
./bazel-bin/samples/cpp/2_Concepts_and_Techniques/particles/particles_demo
./bazel-bin/samples/cpp/2_Concepts_and_Techniques/particles/particles_demo 32768
```

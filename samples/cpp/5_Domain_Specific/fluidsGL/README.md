# fluidsGL

A headless CUDA fluid step: periodic semi-Lagrangian velocity advection,
cuFFT-based spectral diffusion and incompressibility projection, and particle
advection. A sinusoidal shear flow has an analytical reference for all grid
cells and particles, including periodic wrapping. This is a reduced simulation;
interactive force injection, OpenGL buffer sharing and rendering are omitted.

Requires CUDA and cuFFT. No display is needed. A missing CUDA device returns
SKIP (77); computation or validation errors return failure.

Build: `bazel build //samples/cpp/5_Domain_Specific/fluidsGL:fluidsGL_demo_executable`

Run: `bazel run //samples/cpp/5_Domain_Specific/fluidsGL:fluidsGL_demo_executable`

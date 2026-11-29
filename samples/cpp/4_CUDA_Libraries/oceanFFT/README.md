# Headless CUDA Ocean FFT

This headless adaptation retains the upstream ocean sample's Phillips-style
wave spectrum, time-dependent dispersion, cuFFT inverse transform, and
centered spatial height field. A fixed seed makes the spectrum deterministic;
the output is checked against a CPU direct inverse-DFT reference.

OpenGL rendering, GLUT input, shader loading, and graphical interop are
intentionally omitted, so this target needs CUDA/cuFFT but no display server or
OpenGL/windowing libraries. The Bazel target is compiled for SM 7.5 or newer.

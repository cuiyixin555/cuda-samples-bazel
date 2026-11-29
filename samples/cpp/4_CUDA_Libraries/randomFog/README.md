# randomFog

A headless port of the upstream CURAND random-fog sample. It uses CURAND's XORWOW pseudo-random generator and Sobol quasi-random generator to create uniformly distributed points in the default unit-sphere shape, then reports their mean radius and checks coordinate bounds.

OpenGL/freeglut rendering and interactive controls are intentionally omitted so this target runs on headless systems. It requires the CUDA Toolkit CURAND library and a CUDA-capable device.

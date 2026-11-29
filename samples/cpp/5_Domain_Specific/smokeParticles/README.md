# smokeParticles

Runs a headless particle integration step with age, gravity, procedural noise,
damping and Thrust depth sorting. The synthetic sinusoidal noise replaces the
upstream 3D noise texture; results are checked against a CPU reference.
Rendering, volumetric shadows and OpenGL sharing are omitted.

Requires CUDA and Thrust. A missing CUDA device returns SKIP (77); computation
or validation errors return failure. No display is needed.

Build: `bazel build //samples/cpp/5_Domain_Specific/smokeParticles:smokeParticles_demo_executable`

Run: `bazel run //samples/cpp/5_Domain_Specific/smokeParticles:smokeParticles_demo_executable`

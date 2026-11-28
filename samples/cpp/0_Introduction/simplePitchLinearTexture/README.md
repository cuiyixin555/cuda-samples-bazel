# simplePitchLinearTexture

Two texture objects, one backed by pitched device memory and the other by a
CUDA array, apply the same wrapped 2D shift. The input has non-aligned
dimensions so pitch and edge handling are exercised. Every output is checked
against a CPU reference.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/simplePitchLinearTexture:simple_pitch_linear_texture_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simplePitchLinearTexture/simple_pitch_linear_texture_demo
```

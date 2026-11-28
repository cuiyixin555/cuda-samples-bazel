# simpleLayeredTexture

A five-layer 512x512 CUDA array is sampled using a layered 2D texture object
with normalized coordinates and linear filtering. A kernel transforms each
layer independently; the host checks every result against the input.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/simpleLayeredTexture:simple_layered_texture_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleLayeredTexture/simple_layered_texture_demo
```

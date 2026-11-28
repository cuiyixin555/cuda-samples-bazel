# simpleCubemapTexture

Six 64x64 faces are stored in a CUDA cubemap array. A kernel samples the
centers of all faces using direction vectors and linear filtering, then negates
each value. The host checks every face and pixel against the input.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/simpleCubemapTexture:simple_cubemap_texture_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleCubemapTexture/simple_cubemap_texture_demo
```

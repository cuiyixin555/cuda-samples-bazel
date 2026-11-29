# Bindless texture objects

This headless test creates three CUDA mipmapped arrays, builds their mip levels
with surface writes, stores texture-object handles in a small atlas, and
renders samples through those handles. It checks the resulting pixels against
the atlas selection. The GPU path is exercised without requiring a window
system or OpenGL.

Build with `bazel build //samples/cpp/3_CUDA_Features/bindlessTexture:bindless_texture_demo_executable`
and run `bazel-bin/samples/cpp/3_CUDA_Features/bindlessTexture/bindlessTexture_demo`.

# simpleTextureDrv

The Driver API loads a PTX module, copies a PGM image into a CUDA array, creates
a normalized, wrap-addressed, linearly filtered texture object and rotates it
by 0.5 radians. It checks every pixel against a CPU reference and compares the
saved image against the supplied reference using the original 0.005 tolerance
and 15% threshold. It shares PGM handling and NVIDIA image assets with
[simpleTexture](../simpleTexture/README.md).

Run from the repository root to use the default images, or pass an input and
reference P5/255 PGM pair after the output path. The output cannot overwrite
either input image. The original `-device` and `-regression` options are not
implemented; device 0 and an explicit output path are used. PTX replaces the
original fatbin.

Requires Bazel 9+, CUDA Toolkit (`nvcc` on `PATH`), its `lib64/stubs` driver
link library and a compatible GPU and NVIDIA driver. The runtime linker must
find the real `libcuda.so.1`; never add the stubs directory to `LD_LIBRARY_PATH`.

```bash
bazel build //samples/cpp/0_Introduction/simpleTextureDrv:simple_texture_drv_demo_executable
dir=./bazel-bin/samples/cpp/0_Introduction/simpleTextureDrv
"$dir/simple_texture_drv_demo" "$dir/simple_texture_drv.ptx" /tmp/simple_texture_drv_out.pgm
```

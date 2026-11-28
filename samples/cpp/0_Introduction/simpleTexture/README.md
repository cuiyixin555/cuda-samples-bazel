# simpleTexture

Rotates a PGM image by 0.5 radians using a CUDA 2D array and normalized,
wrap-addressed, linearly filtered texture fetches. Every pixel is also checked
against a CPU bilinear calculation. The saved 8-bit image is compared with the
reference using the original sample's 0.005 tolerance and 15% mismatch limit.
The supplied input and reference images are from NVIDIA's CUDA Samples; see
[`data/LICENSE`](data/LICENSE).

Run from the repository root to use the supplied images. The default output is
`simple_texture_out.pgm` in the current directory; an existing output file may
be overwritten, but the input and reference cannot be overwritten.

```bash
bazel build //samples/cpp/0_Introduction/simpleTexture:simple_texture_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleTexture/simple_texture_demo \
  --output /tmp/simple_texture_out.pgm
sh samples/cpp/0_Introduction/simpleTexture/simple_texture_test.sh \
  ./bazel-bin/samples/cpp/0_Introduction/simpleTexture/simple_texture_demo
```

Use `--input input.pgm --reference reference.pgm` to select another pair;
both must have the same dimensions and use binary P5 with max value 255.
The original sample's `-device` and `-regression` options are not implemented.
This version uses device 0, supports dimensions not divisible by the block
size, and takes a separate output path rather than writing beside the input.
Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

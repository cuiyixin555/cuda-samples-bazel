# segmentationTreeThrust

Builds a hierarchical image segmentation using Boruvka's minimum-spanning-tree
algorithm on a 4-connected pixel graph, with CUDA kernels and Thrust
primitives. It writes the segmentation levels as PPM images and checks levels
00 and 09 against the bundled references (per-channel tolerance 5, fewer than
15% mismatching pixels).

The original CUDA Samples algorithm is retained; CUDA Samples helper headers
are replaced by checked runtime calls and local P6 PPM input/output and
comparison routines. Default image/reference files are read relative to the
repository root. `--image` selects a different P6/255 image; `--output-dir`
changes the output directory. The supplied test and reference images are from
the upstream sample distribution.

Requires Bazel 9+, CUDA Toolkit (`nvcc` on `PATH`), Thrust headers and a
CUDA-capable GPU. The default 1280x960 input uses substantial device memory
and may take several seconds.

```bash
bazel build //samples/cpp/2_Concepts_and_Techniques/segmentationTreeThrust:segmentation_tree_demo_executable
./bazel-bin/samples/cpp/2_Concepts_and_Techniques/segmentationTreeThrust/segmentation_tree_demo
```

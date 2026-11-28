# simpleMultiCopy

Ten distinct frames are processed using one stream and then four streams.
Each stream owns pinned input/output buffers, device buffers and a completion
event. A slot is verified and reused only after its prior transfer and kernel
complete. Each frame is enqueued as input copy, increment kernel and output
copy on the same stream, rather than the original sample's interleaving of
the current kernel and next frame's upload. CUDA events measure the whole
pipeline, including GPU idle time while the CPU prepares and checks frames;
these times are not directly comparable to the original sample's benchmark.
The kernel is warmed up before measurement. Every frame is checked.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.
Transfer/compute overlap depends on the device.

```bash
bazel build //samples/cpp/0_Introduction/simpleMultiCopy:simple_multi_copy_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleMultiCopy/simple_multi_copy_demo
sh samples/cpp/0_Introduction/simpleMultiCopy/simple_multi_copy_test.sh \
  ./bazel-bin/samples/cpp/0_Introduction/simpleMultiCopy/simple_multi_copy_demo
```

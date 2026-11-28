# simplePrintf

This example uses device-side `printf` from a two-dimensional grid of
three-dimensional blocks. Each of the 32 threads prints its linear block and
thread index and the value 10. Output ordering is nondeterministic.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/simplePrintf:simple_printf_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simplePrintf/simple_printf_demo
sh samples/cpp/0_Introduction/simplePrintf/simple_printf_test.sh \
  ./bazel-bin/samples/cpp/0_Introduction/simplePrintf/simple_printf_demo
```

The test checks that each block/thread pair appears exactly once, independent of
output order. The demo reports CUDA launch and synchronization errors.

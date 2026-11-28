# simpleCallback

A worker thread initializes pinned host memory and enqueues a host-to-device
copy, an increment kernel, a device-to-host copy and a host callback on one
CUDA stream. The callback validates every result without calling CUDA APIs.
The main thread joins the worker and synchronizes the stream before cleanup.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`), a CUDA-capable GPU and
a host compiler with C++ threading support.

```bash
bazel build //samples/cpp/0_Introduction/simpleCallback:simple_callback_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleCallback/simple_callback_demo
```

The program exits successfully only if the callback ran, every value matched,
and CUDA operations and cleanup succeeded.

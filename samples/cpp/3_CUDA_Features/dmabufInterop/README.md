# CUDA dma-buf interoperability

On Linux, this test exports a page-aligned CUDA-pinned host allocation as a
dma-buf, imports it as CUDA external memory, and checks a GPU-written pattern.
It exercises both a same-process round-trip and descriptor transfer to a
separate child using Unix-socket `SCM_RIGHTS`. Cross-GPU sharing is omitted;
the original example treats that path as optional. Exit 77 means the current
platform/device does not report the required dma-buf capabilities.

Build and run with `bazel run //samples/cpp/3_CUDA_Features/dmabufInterop:dmabuf_interop_demo_executable`.

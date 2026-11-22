# asyncAPI

This sample demonstrates the use of CUDA events and asynchronous APIs. The
program asynchronously copies data to the GPU, launches an addition kernel, and
then asynchronously copies the results back to the host. While the GPU is
working, the CPU performs its own loop using `cudaEventQuery`. Finally, the
program validates every result element.

## Prerequisites

- Bazel 9+
- NVIDIA CUDA Toolkit (`nvcc` must be on `PATH`)
- A CUDA-capable NVIDIA GPU and driver

## Build

Run the following command from the repository root:

```bash
bazel build //samples/cpp/0_Introduction/asyncAPI:async_api_demo_executable
```

## Run

By default, the sample processes 16,777,216 integers:

```bash
./bazel-bin/samples/cpp/0_Introduction/asyncAPI/async_api_demo
```

You can also provide a smaller or larger positive number of elements:

```bash
./bazel-bin/samples/cpp/0_Introduction/asyncAPI/async_api_demo 1048576
```

If all results are correct, the program exits with code 0 and prints:

```text
Test PASSED
```

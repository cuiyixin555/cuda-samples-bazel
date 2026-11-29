# simple

This demo compiles the preserved NVIDIA `simple-gpu64.ll` input to PTX through
libNVVM, loads the PTX with the CUDA Driver API, launches the `simple` kernel,
and verifies all 32 output values.

```sh
bazel run //samples/cpp/7_libNVVM/simple:simple_demo_executable
```

An alternate NVVM IR filename may be passed after `--`. It must define the
`simple` kernel accepting one `int*` argument. The host needs a CUDA toolkit
with libNVVM and a CUDA-capable GPU. The Bazel rule derives the toolkit root
from `nvcc`; set `--action_env=CUDA_HOME=/path/to/cuda` when the toolkit is
installed outside the default locations.

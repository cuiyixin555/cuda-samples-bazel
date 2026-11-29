# device-side-launch

The upstream NVVM IR recursively launches a kernel at depths 0 through 3
using `cudaGetParameterBufferV2` and `cudaLaunchDeviceV2`. The demo compiles
the IR with libNVVM for the detected GPU, links the PTX with `libcudadevrt.a`
using the CUDA Driver JIT linker, and executes it. The IR additionally records
each depth and any launch error; the host synchronizes and checks all four
results before reporting PASS.

```sh
bazel run //samples/cpp/7_libNVVM/device-side-launch:device_side_launch_demo_executable
```

Requires Linux x86-64, a CUDA toolkit with libNVVM and the device runtime,
the CUDA driver, `xxd`, and a GPU with compute capability 7.5 or newer.
The build derives the toolkit root from `nvcc` or uses `/usr/local/cuda`. To
select another toolkit, pass `--action_env=CUDA_HOME=/path/to/cuda` to Bazel.
The IR is embedded in the executable, while libNVVM and `libcudadevrt.a`
remain toolkit runtime dependencies. Missing/incompatible hardware or driver
configurations are reported as `SKIP` with exit code 77; execution,
compilation, linking, and verification errors report `FAIL` with a nonzero
exit code.

`dsl-gpu64.ll` is adapted from NVIDIA's CUDA Samples and retains its BSD license.

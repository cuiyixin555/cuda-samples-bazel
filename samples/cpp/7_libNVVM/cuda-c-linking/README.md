# cuda-c-linking

This sample uses the LLVM C++ API to generate NVVM IR containing a call to an
externally defined device function. It compiles that IR to PTX with libNVVM,
then uses the CUDA Driver API JIT linker to link the PTX with a CUDA C device
library and executes the resulting CUBIN. The kernel writes a Mandelbrot image
to `mandelbrot.dds`.

The Bazel target builds `cuda-c-linking.cu` into `libmathfuncs64.a` with
`nvcc`, then links the demo against LLVM, libNVVM, and the CUDA Driver API.
Required tools and libraries are CUDA Toolkit (including NVVM development
files), `nvcc`, and LLVM development tools (`llvm-config`, version 7 or newer).
The build requires the CUDA and LLVM toolchains to be available on `PATH`.

```sh
bazel build //samples/cpp/7_libNVVM/cuda-c-linking:cuda_c_linking_demo_executable
bazel run //samples/cpp/7_libNVVM/cuda-c-linking:cuda_c_linking_demo_executable
```

LLVM 15 and newer emit opaque pointers, which libNVVM accepts only for
Blackwell and later GPUs. On older GPUs the demo builds successfully and exits
with status 2 after explaining the unmet toolchain/device requirement. In
particular, LLVM 18 and an Ada GPU report this skip condition.

Optional arguments `-save-ir`, `-save-ptx`, and `-save-cubin` write the generated
LLVM IR, PTX, or linked CUBIN to the current working directory.

The upstream NVIDIA BSD-licensed source files retain their complete license
notices; the Bazel build and sample header are authored under the repository's
MIT license.

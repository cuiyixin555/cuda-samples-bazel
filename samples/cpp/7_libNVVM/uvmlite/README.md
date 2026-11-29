# uvmlite

The demo compiles NVIDIA's NVVM IR with libNVVM and loads the resulting PTX
using the CUDA Driver API. It queries both globals and their managed and host
pointer attributes, checks their initial values (10 and 100), modifies them on
the host, launches the kernel, synchronizes, and checks the final values
(31 and 141).

```sh
bazel run //samples/cpp/7_libNVVM/uvmlite:uvmlite_demo_executable
```

Requires Linux x86-64, a CUDA toolkit with libNVVM, the CUDA driver, `xxd`,
and a GPU with compute capability 7.5 or newer, managed memory, and unified
addressing. The build uses `/usr/local/cuda`; to select another toolkit, add
for example `--action_env=CUDA_HOME=/path/to/cuda` to the Bazel command. The IR
is embedded in the executable; libNVVM remains a runtime dependency.
Missing/incompatible hardware or driver configurations are reported as
`SKIP` with exit code 77; compilation, execution, and verification errors
report `FAIL` with a nonzero exit code.

`uvmlite64.ll` is from NVIDIA's CUDA Samples and retains its BSD license.

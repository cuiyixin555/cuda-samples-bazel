# ptxgen

This NVVM IR compiler verifies one or more IR modules, links the selected
toolkit's libdevice bitcode, and writes generated PTX to standard output. NVVM
options (such as `-arch=compute_89`) can be mixed with input file names. If no
architecture is supplied, `compute_75` is selected.

```sh
bazel run //samples/cpp/7_libNVVM/ptxgen:ptxgen_demo_executable -- \
  -arch=compute_89 samples/cpp/7_libNVVM/ptxgen/test.ll
```

The `test.ll` asset is the upstream NVVM IR fixture. The executable links
against `libnvvm.so` from the toolkit inferred from `nvcc` and uses
`$CUDA_HOME/nvvm/libdevice/libdevice.10.bc`. If CUDA is not installed under
`/usr/local/cuda`, set `CUDA_HOME` in the environment when running the demo.

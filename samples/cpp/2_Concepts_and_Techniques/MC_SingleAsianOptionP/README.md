# MC_SingleAsianOptionP

## Description
Monte Carlo prices a single arithmetic-average European Asian call option with inline cuRAND pseudorandom path generation. It compares against the NVIDIA reference value 5.162534.

## Build and run
```sh
bazel build --symlink_prefix=/ //samples/cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP:*_demo_executable
bazel-bin/samples/cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/MC_SingleAsianOptionP_demo
```
CUDA-derived implementation code retains the NVIDIA BSD 3-Clause notice.

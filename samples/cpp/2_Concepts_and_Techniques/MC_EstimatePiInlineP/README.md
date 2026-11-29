# MC_EstimatePiInlineP

## Description
Monte Carlo estimation of pi using inline pseudo-random numbers. Derived from the NVIDIA CUDA Samples implementation.

## Build and run
```sh
bazel build --symlink_prefix=/ //samples/cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP:*_demo_executable
bazel-bin/samples/cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/MC_EstimatePiInlineP_demo
```

The executable accepts `--sims=<N>` and `--precision=double`; default precision is single. A run is successful only when it prints `Test PASSED`.

## NVIDIA license
CUDA-derived implementation code retains the NVIDIA BSD 3-Clause notice.

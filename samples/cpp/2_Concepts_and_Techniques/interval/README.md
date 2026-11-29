# interval

## Description
GPU interval-root search for each of 65,536 equations of the form `(x-1)^2 + alpha*x = 0`. Three implementation modes are accepted with `--n=0`, `--n=1`, or `--n=2`.

## Build and run
```sh
bazel build --symlink_prefix=/ //samples/cpp/2_Concepts_and_Techniques/interval:*_demo_executable
bazel-bin/samples/cpp/2_Concepts_and_Techniques/interval/interval_demo --n=0
```
The original Boost CPU comparison and timing display are omitted.

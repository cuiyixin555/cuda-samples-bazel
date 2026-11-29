# scalarProd

## Description
Computes scalar products for 256 pairs of 4096-element vectors and compares GPU results with a CPU reference.

## Build and run
```sh
bazel build --symlink_prefix=/ //samples/cpp/2_Concepts_and_Techniques/scalarProd:*_demo_executable
bazel-bin/samples/cpp/2_Concepts_and_Techniques/scalarProd/scalarProd_demo
```
The original timing and command-line device-selection options are omitted.

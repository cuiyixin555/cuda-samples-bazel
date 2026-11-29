# inlinePTX

## Description
Demonstrates reading the current warp lane ID with inline PTX and validates lane IDs against `elemID % 32`.

## Build and run
```sh
bazel build --symlink_prefix=/ //samples/cpp/2_Concepts_and_Techniques/inlinePTX:*_demo_executable
bazel-bin/samples/cpp/2_Concepts_and_Techniques/inlinePTX/inlinePTX_demo
```
The original interactive prompt and CUDA device-selection framework flags are omitted.

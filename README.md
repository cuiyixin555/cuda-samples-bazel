![CUDA Samples Bazel](asserts/cuda-samples-bazel.png)

# CUDA Samples Bazel Build
This is CUDA Samples with Bazel Build

# Update the CUDA rules for [Bazel](https://bazel.build)

This repository contains [Starlark](https://github.com/bazelbuild/starlark) implementation of CUDA rules in Bazel.

These rules provide some macros and rules that make it easier to build CUDA with Bazel.

## Sample Documentation

Each implemented C++ sample keeps its entry point in `<name>_demo.cpp` and
its CUDA implementation and interface in `<name>.cu` and `<name>.h`.

| Sample | Documentation |
| --- | --- |
| `0_Introduction/UnifiedMemoryStreams` | [README](samples/cpp/0_Introduction/UnifiedMemoryStreams/README.md) |
| `0_Introduction/async_api` | [README](samples/cpp/0_Introduction/asyncAPI/README.md) |
| `0_Introduction/clock` | [README](samples/cpp/0_Introduction/clock/README.md) |
| `0_Introduction/cudaOpenMP` | [README](samples/cpp/0_Introduction/cudaOpenMP/README.md) |
| `0_Introduction/fp16ScalarProduct` | [README](samples/cpp/0_Introduction/fp16ScalarProduct/README.md) |
| `0_Introduction/matrixMul` | [README](samples/cpp/0_Introduction/matrixMul/README.md) |
| `0_Introduction/matrixMulDrv` | [README](samples/cpp/0_Introduction/matrixMulDrv/README.md) |
| `0_Introduction/matrixMulDynlinkJIT` | [README](samples/cpp/0_Introduction/matrixMulDynlinkJIT/README.md) |
| `0_Introduction/simpleAWBarrier` | [README](samples/cpp/0_Introduction/simpleAWBarrier/README.md) |
| `0_Introduction/simpleAssert` | [README](samples/cpp/0_Introduction/simpleAssert/README.md) |
| `0_Introduction/simpleAtomicIntrinsics` | [README](samples/cpp/0_Introduction/simpleAtomicIntrinsics/README.md) |
| `0_Introduction/simpleAttributes` | [README](samples/cpp/0_Introduction/simpleAttributes/README.md) |
| `0_Introduction/simpleCallback` | [README](samples/cpp/0_Introduction/simpleCallback/README.md) |
| `0_Introduction/simpleCUDA2GL` | [README](samples/cpp/0_Introduction/simpleCUDA2GL/README.md) |
| `0_Introduction/simpleCooperativeGroups` | [README](samples/cpp/0_Introduction/simpleCooperativeGroups/README.md) |
| `0_Introduction/simpleCubemapTexture` | [README](samples/cpp/0_Introduction/simpleCubemapTexture/README.md) |
| `0_Introduction/simpleDrvRuntime` | [README](samples/cpp/0_Introduction/simpleDrvRuntime/README.md) |
| `0_Introduction/simpleIPC` | [README](samples/cpp/0_Introduction/simpleIPC/README.md) |
| `0_Introduction/simpleLayeredTexture` | [README](samples/cpp/0_Introduction/simpleLayeredTexture/README.md) |
| `0_Introduction/simpleMPI` | [README](samples/cpp/0_Introduction/simpleMPI/README.md) |
| `0_Introduction/simpleMultiCopy` | [README](samples/cpp/0_Introduction/simpleMultiCopy/README.md) |
| `0_Introduction/simpleMultiGPU` | [README](samples/cpp/0_Introduction/simpleMultiGPU/README.md) |
| `0_Introduction/simpleP2P` | [README](samples/cpp/0_Introduction/simpleP2P/README.md) |
| `0_Introduction/simplePitchLinearTexture` | [README](samples/cpp/0_Introduction/simplePitchLinearTexture/README.md) |
| `0_Introduction/simplePrintf` | [README](samples/cpp/0_Introduction/simplePrintf/README.md) |
| `0_Introduction/simpleStreams` | [README](samples/cpp/0_Introduction/simpleStreams/README.md) |
| `0_Introduction/simpleSurfaceWrite` | [README](samples/cpp/0_Introduction/simpleSurfaceWrite/README.md) |
| `0_Introduction/simpleTexture` | [README](samples/cpp/0_Introduction/simpleTexture/README.md) |
| `0_Introduction/simpleTexture3D` | [README](samples/cpp/0_Introduction/simpleTexture3D/README.md) |
| `0_Introduction/simpleTextureDrv` | [README](samples/cpp/0_Introduction/simpleTextureDrv/README.md) |
| `0_Introduction/simpleVoteIntrinsics` | [README](samples/cpp/0_Introduction/simpleVoteIntrinsics/README.md) |
| `0_Introduction/simpleZeroCopy` | [README](samples/cpp/0_Introduction/simpleZeroCopy/README.md) |
| `0_Introduction/systemWideAtomics` | [README](samples/cpp/0_Introduction/systemWideAtomics/README.md) |
| `0_Introduction/vectorAdd` | [README](samples/cpp/0_Introduction/vectorAdd/README.md) |
| `0_Introduction/vectorAddDrv` | [README](samples/cpp/0_Introduction/vectorAddDrv/README.md) |
| `0_Introduction/vectorAddMMAP` | [README](samples/cpp/0_Introduction/vectorAddMMAP/README.md) |
| `0_Introduction/vectorAdd_nvrtc` | [README](samples/cpp/0_Introduction/vectorAdd_nvrtc/README.md) |
| `1_Utilities/deviceQuery` | [README](samples/cpp/1_Utilities/deviceQuery/README.md) |
| `1_Utilities/deviceQueryDrv` | [README](samples/cpp/1_Utilities/deviceQueryDrv/README.md) |
| `1_Utilities/topologyQuery` | [README](samples/cpp/1_Utilities/topologyQuery/README.md) |

## Getting Started
You can open the directory demos to test some UT for fun

```bash
$ cd ./demos
$ bazel build //0_practice/basic/...
$ bazel build //0_practice/basic_macros/...
$ bazel build //0_practice/cublas/...
$ bazel build //0_practice/if_cuda/...
$ bazel build //0_practice/nccl/...
$ bazel build //0_practice/rdc/...
$ bazel build //0_practice/thrust/...
$ bazel build //1_introduction/UnifiedMemoryStreams/...
```

And you can get the binary file in the folder
```bash
$ ./bazel-bin/0_practice/basic/main
$ ./bazel-bin/0_practice/basic_macros/main
$ ./bazel-bin/0_practice/cublas/main
$ ./bazel-bin/0_practice/if_cuda/main
$ ./bazel-bin/0_practice/nccl/main
$ ./bazel-bin/0_practice/rdc/main
$ ./bazel-bin/0_practice/thrust/main
$ ./bazel-bin/1_introduction/UnifiedMemoryStreams/main
```

## Reference

- [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples)
- [Bazel CUDA rules](https://github.com/bazel-contrib/rules_cuda)

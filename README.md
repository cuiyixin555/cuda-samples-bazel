![CUDA Samples Bazel](asserts/cuda-samples-bazel.png)

# CUDA Samples Bazel Build
This is CUDA Samples with Bazel Build

# Update the CUDA rules for [Bazel](https://bazel.build)

This repository contains [Starlark](https://github.com/bazelbuild/starlark) implementation of CUDA rules in Bazel.

These rules provide some macros and rules that make it easier to build CUDA with Bazel.

## Sample Documentation

Each implemented C++ sample keeps its entry point in `<name>_demo.cpp` and
its CUDA implementation and interface in `<name>.cu` and `<name>.h`.
Python CUDA samples use `<name>_demo.cpp` as a Bazel-built launcher paired
with `<name>.py`; the launcher uses `PYTHON` (default `python3`) and forwards
command-line arguments to the Python implementation.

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
| `2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU` | [README](samples/cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/README.md) |
| `2_Concepts_and_Techniques/EGLStream_CUDA_Interop` | [README](samples/cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/README.md) |
| `2_Concepts_and_Techniques/FunctionPointers` | [README](samples/cpp/2_Concepts_and_Techniques/FunctionPointers/README.md) |
| `2_Concepts_and_Techniques/MC_EstimatePiInlineP` | [README](samples/cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/README.md) |
| `2_Concepts_and_Techniques/MC_EstimatePiInlineQ` | [README](samples/cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/README.md) |
| `2_Concepts_and_Techniques/MC_EstimatePiP` | [README](samples/cpp/2_Concepts_and_Techniques/MC_EstimatePiP/README.md) |
| `2_Concepts_and_Techniques/MC_EstimatePiQ` | [README](samples/cpp/2_Concepts_and_Techniques/MC_EstimatePiQ/README.md) |
| `2_Concepts_and_Techniques/MC_SingleAsianOptionP` | [README](samples/cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/README.md) |
| `2_Concepts_and_Techniques/boxFilter` | [README](samples/cpp/2_Concepts_and_Techniques/boxFilter/README.md) |
| `2_Concepts_and_Techniques/convolutionSeparable` | [README](samples/cpp/2_Concepts_and_Techniques/convolutionSeparable/README.md) |
| `2_Concepts_and_Techniques/convolutionTexture` | [README](samples/cpp/2_Concepts_and_Techniques/convolutionTexture/README.md) |
| `2_Concepts_and_Techniques/dct8x8` | [README](samples/cpp/2_Concepts_and_Techniques/dct8x8/README.md) |
| `2_Concepts_and_Techniques/eigenvalues` | [README](samples/cpp/2_Concepts_and_Techniques/eigenvalues/README.md) |
| `2_Concepts_and_Techniques/histogram` | [README](samples/cpp/2_Concepts_and_Techniques/histogram/README.md) |
| `2_Concepts_and_Techniques/imageDenoising` | [README](samples/cpp/2_Concepts_and_Techniques/imageDenoising/README.md) |
| `2_Concepts_and_Techniques/inlinePTX` | [README](samples/cpp/2_Concepts_and_Techniques/inlinePTX/README.md) |
| `2_Concepts_and_Techniques/interval` | [README](samples/cpp/2_Concepts_and_Techniques/interval/README.md) |
| `2_Concepts_and_Techniques/particles` | [README](samples/cpp/2_Concepts_and_Techniques/particles/README.md) |
| `2_Concepts_and_Techniques/radixSortThrust` | [README](samples/cpp/2_Concepts_and_Techniques/radixSortThrust/README.md) |
| `2_Concepts_and_Techniques/reduction` | [README](samples/cpp/2_Concepts_and_Techniques/reduction/README.md) |
| `2_Concepts_and_Techniques/reductionMultiBlockCG` | [README](samples/cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/README.md) |
| `2_Concepts_and_Techniques/scalarProd` | [README](samples/cpp/2_Concepts_and_Techniques/scalarProd/README.md) |
| `2_Concepts_and_Techniques/scan` | [README](samples/cpp/2_Concepts_and_Techniques/scan/README.md) |
| `2_Concepts_and_Techniques/segmentationTreeThrust` | [README](samples/cpp/2_Concepts_and_Techniques/segmentationTreeThrust/README.md) |
| `2_Concepts_and_Techniques/shfl_scan` | [README](samples/cpp/2_Concepts_and_Techniques/shfl_scan/README.md) |
| `2_Concepts_and_Techniques/sortingNetworks` | [README](samples/cpp/2_Concepts_and_Techniques/sortingNetworks/README.md) |
| `2_Concepts_and_Techniques/streamOrderedAllocation` | [README](samples/cpp/2_Concepts_and_Techniques/streamOrderedAllocation/README.md) |
| `2_Concepts_and_Techniques/streamOrderedAllocationIPC` | [README](samples/cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/README.md) |
| `2_Concepts_and_Techniques/streamOrderedAllocationP2P` | [README](samples/cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/README.md) |
| `2_Concepts_and_Techniques/threadFenceReduction` | [README](samples/cpp/2_Concepts_and_Techniques/threadFenceReduction/README.md) |
| `2_Concepts_and_Techniques/threadMigration` | [README](samples/cpp/2_Concepts_and_Techniques/threadMigration/README.md) |
| `3_CUDA_Features/StreamPriorities` | [README](samples/cpp/3_CUDA_Features/StreamPriorities/README.md) |
| `3_CUDA_Features/bf16TensorCoreGemm` | [README](samples/cpp/3_CUDA_Features/bf16TensorCoreGemm/README.md) |
| `3_CUDA_Features/binaryPartitionCG` | [README](samples/cpp/3_CUDA_Features/binaryPartitionCG/README.md) |
| `3_CUDA_Features/bindlessTexture` | [README](samples/cpp/3_CUDA_Features/bindlessTexture/README.md) |
| `3_CUDA_Features/cdpAdvancedQuicksort` | [README](samples/cpp/3_CUDA_Features/cdpAdvancedQuicksort/README.md) |
| `3_CUDA_Features/cdpBezierTessellation` | [README](samples/cpp/3_CUDA_Features/cdpBezierTessellation/README.md) |
| `3_CUDA_Features/cdpQuadtree` | [README](samples/cpp/3_CUDA_Features/cdpQuadtree/README.md) |
| `3_CUDA_Features/cdpSimplePrint` | [README](samples/cpp/3_CUDA_Features/cdpSimplePrint/README.md) |
| `3_CUDA_Features/cdpSimpleQuicksort` | [README](samples/cpp/3_CUDA_Features/cdpSimpleQuicksort/README.md) |
| `3_CUDA_Features/cftUnicastPut` | [README](samples/cpp/3_CUDA_Features/cftUnicastPut/README.md) |
| `3_CUDA_Features/cudaCompressibleMemory` | [README](samples/cpp/3_CUDA_Features/cudaCompressibleMemory/README.md) |
| `3_CUDA_Features/cudaTensorCoreGemm` | [README](samples/cpp/3_CUDA_Features/cudaTensorCoreGemm/README.md) |
| `3_CUDA_Features/dmabufInterop` | [README](samples/cpp/3_CUDA_Features/dmabufInterop/README.md) |
| `3_CUDA_Features/dmmaTensorCoreGemm` | [README](samples/cpp/3_CUDA_Features/dmmaTensorCoreGemm/README.md) |
| `3_CUDA_Features/globalToShmemAsyncCopy` | [README](samples/cpp/3_CUDA_Features/globalToShmemAsyncCopy/README.md) |
| `3_CUDA_Features/graphConditionalNodes` | [README](samples/cpp/3_CUDA_Features/graphConditionalNodes/README.md) |
| `3_CUDA_Features/graphMemoryFootprint` | [README](samples/cpp/3_CUDA_Features/graphMemoryFootprint/README.md) |
| `3_CUDA_Features/graphMemoryNodes` | [README](samples/cpp/3_CUDA_Features/graphMemoryNodes/README.md) |
| `3_CUDA_Features/immaTensorCoreGemm` | [README](samples/cpp/3_CUDA_Features/immaTensorCoreGemm/README.md) |
| `3_CUDA_Features/jacobiCudaGraphs` | [README](samples/cpp/3_CUDA_Features/jacobiCudaGraphs/README.md) |
| `3_CUDA_Features/localityDomains` | [README](samples/cpp/3_CUDA_Features/localityDomains/README.md) |
| `3_CUDA_Features/localityDomainsDrv` | [README](samples/cpp/3_CUDA_Features/localityDomainsDrv/README.md) |
| `3_CUDA_Features/memMapIPCDrv` | [README](samples/cpp/3_CUDA_Features/memMapIPCDrv/README.md) |
| `3_CUDA_Features/newdelete` | [README](samples/cpp/3_CUDA_Features/newdelete/README.md) |
| `3_CUDA_Features/ptxjit` | [README](samples/cpp/3_CUDA_Features/ptxjit/README.md) |
| `3_CUDA_Features/simpleCudaGraphs` | [README](samples/cpp/3_CUDA_Features/simpleCudaGraphs/README.md) |
| `3_CUDA_Features/tf32TensorCoreGemm` | [README](samples/cpp/3_CUDA_Features/tf32TensorCoreGemm/README.md) |
| `3_CUDA_Features/warpAggregatedAtomicsCG` | [README](samples/cpp/3_CUDA_Features/warpAggregatedAtomicsCG/README.md) |
| `4_CUDA_Libraries/conjugateGradientCudaGraphs` | [README](samples/cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/README.md) |
| `4_CUDA_Libraries/conjugateGradientMultiBlockCG` | [README](samples/cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/README.md) |
| `4_CUDA_Libraries/conjugateGradientMultiDeviceCG` | [README](samples/cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/README.md) |
| `4_CUDA_Libraries/cubDeviceFind` | [README](samples/cpp/4_CUDA_Libraries/cubDeviceFind/README.md) |
| `4_CUDA_Libraries/cubDeviceSegmentedScan` | [README](samples/cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/README.md) |
| `4_CUDA_Libraries/cubDeviceTransform` | [README](samples/cpp/4_CUDA_Libraries/cubDeviceTransform/README.md) |
| `4_CUDA_Libraries/cudaNvSci` | [README](samples/cpp/4_CUDA_Libraries/cudaNvSci/README.md) |
| `4_CUDA_Libraries/jitLto` | [README](samples/cpp/4_CUDA_Libraries/jitLto/README.md) |
| `4_CUDA_Libraries/libcuxxMdspan` | [README](samples/cpp/4_CUDA_Libraries/libcuxxMdspan/README.md) |
| `4_CUDA_Libraries/libcuxxRandom` | [README](samples/cpp/4_CUDA_Libraries/libcuxxRandom/README.md) |
| `4_CUDA_Libraries/lineOfSight` | [README](samples/cpp/4_CUDA_Libraries/lineOfSight/README.md) |
| `4_CUDA_Libraries/oceanFFT` | [README](samples/cpp/4_CUDA_Libraries/oceanFFT/README.md) |
| `4_CUDA_Libraries/randomFog` | [README](samples/cpp/4_CUDA_Libraries/randomFog/README.md) |
| `5_Domain_Specific/BlackScholes` | [README](samples/cpp/5_Domain_Specific/BlackScholes/README.md) |
| `5_Domain_Specific/FDTD3d` | [README](samples/cpp/5_Domain_Specific/FDTD3d/README.md) |
| `5_Domain_Specific/HSOpticalFlow` | [README](samples/cpp/5_Domain_Specific/HSOpticalFlow/README.md) |
| `5_Domain_Specific/Mandelbrot` | [README](samples/cpp/5_Domain_Specific/Mandelbrot/README.md) |
| `5_Domain_Specific/MonteCarloMultiGPU` | [README](samples/cpp/5_Domain_Specific/MonteCarloMultiGPU/README.md) |
| `5_Domain_Specific/NV12toBGRandResize` | [README](samples/cpp/5_Domain_Specific/NV12toBGRandResize/README.md) |
| `5_Domain_Specific/SobelFilter` | [README](samples/cpp/5_Domain_Specific/SobelFilter/README.md) |
| `5_Domain_Specific/SobolQRNG` | [README](samples/cpp/5_Domain_Specific/SobolQRNG/README.md) |
| `5_Domain_Specific/bicubicTexture` | [README](samples/cpp/5_Domain_Specific/bicubicTexture/README.md) |
| `5_Domain_Specific/bilateralFilter` | [README](samples/cpp/5_Domain_Specific/bilateralFilter/README.md) |
| `5_Domain_Specific/binomialOptions` | [README](samples/cpp/5_Domain_Specific/binomialOptions/README.md) |
| `5_Domain_Specific/convolutionFFT2D` | [README](samples/cpp/5_Domain_Specific/convolutionFFT2D/README.md) |
| `5_Domain_Specific/dwtHaar1D` | [README](samples/cpp/5_Domain_Specific/dwtHaar1D/README.md) |
| `5_Domain_Specific/dxtc` | [README](samples/cpp/5_Domain_Specific/dxtc/README.md) |
| `5_Domain_Specific/fastWalshTransform` | [README](samples/cpp/5_Domain_Specific/fastWalshTransform/README.md) |
| `5_Domain_Specific/fluidsGL` | [README](samples/cpp/5_Domain_Specific/fluidsGL/README.md) |
| `5_Domain_Specific/marchingCubes` | [README](samples/cpp/5_Domain_Specific/marchingCubes/README.md) |
| `5_Domain_Specific/nbody` | [README](samples/cpp/5_Domain_Specific/nbody/README.md) |
| `5_Domain_Specific/postProcessGL` | [README](samples/cpp/5_Domain_Specific/postProcessGL/README.md) |
| `5_Domain_Specific/quasirandomGenerator` | [README](samples/cpp/5_Domain_Specific/quasirandomGenerator/README.md) |
| `5_Domain_Specific/recursiveGaussian` | [README](samples/cpp/5_Domain_Specific/recursiveGaussian/README.md) |
| `5_Domain_Specific/simpleD3D11` | [README](samples/cpp/5_Domain_Specific/simpleD3D11/README.md) |
| `5_Domain_Specific/simpleD3D11Texture` | [README](samples/cpp/5_Domain_Specific/simpleD3D11Texture/README.md) |
| `5_Domain_Specific/simpleD3D12` | [README](samples/cpp/5_Domain_Specific/simpleD3D12/README.md) |
| `5_Domain_Specific/simpleGL` | [README](samples/cpp/5_Domain_Specific/simpleGL/README.md) |
| `5_Domain_Specific/simpleVulkan` | [README](samples/cpp/5_Domain_Specific/simpleVulkan/README.md) |
| `5_Domain_Specific/simpleVulkanMMAP` | [README](samples/cpp/5_Domain_Specific/simpleVulkanMMAP/README.md) |
| `5_Domain_Specific/smokeParticles` | [README](samples/cpp/5_Domain_Specific/smokeParticles/README.md) |
| `5_Domain_Specific/stereoDisparity` | [README](samples/cpp/5_Domain_Specific/stereoDisparity/README.md) |
| `5_Domain_Specific/volumeFiltering` | [README](samples/cpp/5_Domain_Specific/volumeFiltering/README.md) |
| `5_Domain_Specific/volumeRender` | [README](samples/cpp/5_Domain_Specific/volumeRender/README.md) |
| `5_Domain_Specific/vulkanImageCUDA` | [README](samples/cpp/5_Domain_Specific/vulkanImageCUDA/README.md) |
| `6_Performance/LargeKernelParameter` | [README](samples/cpp/6_Performance/LargeKernelParameter/README.md) |
| `6_Performance/UnifiedMemoryPerf` | [README](samples/cpp/6_Performance/UnifiedMemoryPerf/README.md) |
| `6_Performance/alignedTypes` | [README](samples/cpp/6_Performance/alignedTypes/README.md) |
| `6_Performance/cudaGraphsPerfScaling` | [README](samples/cpp/6_Performance/cudaGraphsPerfScaling/README.md) |
| `6_Performance/transpose` | [README](samples/cpp/6_Performance/transpose/README.md) |
| `7_libNVVM/cuda-c-linking` | [README](samples/cpp/7_libNVVM/cuda-c-linking/README.md) |
| `7_libNVVM/cuda-shared-memory` | [README](samples/cpp/7_libNVVM/cuda-shared-memory/README.md) |
| `7_libNVVM/device-side-launch` | [README](samples/cpp/7_libNVVM/device-side-launch/README.md) |
| `7_libNVVM/ptxgen` | [README](samples/cpp/7_libNVVM/ptxgen/README.md) |
| `7_libNVVM/simple` | [README](samples/cpp/7_libNVVM/simple/README.md) |
| `7_libNVVM/syscalls` | [README](samples/cpp/7_libNVVM/syscalls/README.md) |
| `7_libNVVM/uvmlite` | [README](samples/cpp/7_libNVVM/uvmlite/README.md) |
| `8_Platform_Specific/Tegra/EGLSync_CUDAEvent_Interop` | [README](samples/cpp/8_Platform_Specific/Tegra/EGLSync_CUDAEvent_Interop/README.md) |
| `8_Platform_Specific/Tegra/cuDLAErrorReporting` | [README](samples/cpp/8_Platform_Specific/Tegra/cuDLAErrorReporting/README.md) |
| `8_Platform_Specific/Tegra/cuDLAHybridMode` | [README](samples/cpp/8_Platform_Specific/Tegra/cuDLAHybridMode/README.md) |
| `8_Platform_Specific/Tegra/cuDLALayerwiseStatsHybrid` | [README](samples/cpp/8_Platform_Specific/Tegra/cuDLALayerwiseStatsHybrid/README.md) |
| `8_Platform_Specific/Tegra/cuDLALayerwiseStatsStandalone` | [README](samples/cpp/8_Platform_Specific/Tegra/cuDLALayerwiseStatsStandalone/README.md) |
| `8_Platform_Specific/Tegra/cuDLAStandaloneMode` | [README](samples/cpp/8_Platform_Specific/Tegra/cuDLAStandaloneMode/README.md) |
| `8_Platform_Specific/Tegra/cudaNvSciBufMultiplanar` | [README](samples/cpp/8_Platform_Specific/Tegra/cudaNvSciBufMultiplanar/README.md) |
| `8_Platform_Specific/Tegra/cudaNvSciNvMedia` | [README](samples/cpp/8_Platform_Specific/Tegra/cudaNvSciNvMedia/README.md) |
| `8_Platform_Specific/Tegra/fluidsGLES` | [README](samples/cpp/8_Platform_Specific/Tegra/fluidsGLES/README.md) |
| `8_Platform_Specific/Tegra/nbody_opengles` | [README](samples/cpp/8_Platform_Specific/Tegra/nbody_opengles/README.md) |
| `8_Platform_Specific/Tegra/simpleGLES` | [README](samples/cpp/8_Platform_Specific/Tegra/simpleGLES/README.md) |
| `8_Platform_Specific/Tegra/simpleGLES_EGLOutput` | [README](samples/cpp/8_Platform_Specific/Tegra/simpleGLES_EGLOutput/README.md) |
| `9_CUDA_Tile/helloTile` | [README](samples/cpp/9_CUDA_Tile/helloTile/README.md) |
| `9_CUDA_Tile/tileBmm` | [README](samples/cpp/9_CUDA_Tile/tileBmm/README.md) |
| `9_CUDA_Tile/tileLayerNorm` | [README](samples/cpp/9_CUDA_Tile/tileLayerNorm/README.md) |
| `9_CUDA_Tile/tileMatmul` | [README](samples/cpp/9_CUDA_Tile/tileMatmul/README.md) |
| `9_CUDA_Tile/tileMatmulAutotuner` | [README](samples/cpp/9_CUDA_Tile/tileMatmulAutotuner/README.md) |
| `9_CUDA_Tile/tileRope` | [README](samples/cpp/9_CUDA_Tile/tileRope/README.md) |
| `9_CUDA_Tile/tileSpMV` | [README](samples/cpp/9_CUDA_Tile/tileSpMV/README.md) |
| `9_CUDA_Tile/tileTranspose` | [README](samples/cpp/9_CUDA_Tile/tileTranspose/README.md) |
| `9_CUDA_Tile/tileVectorAdd` | [README](samples/cpp/9_CUDA_Tile/tileVectorAdd/README.md) |
| `10_Safety/sharedCtx` | [README](samples/cpp/10_Safety/sharedCtx/README.md) |
| `python/1_GettingStarted/blurImageUnifiedMemory` | [README](samples/python/1_GettingStarted/blurImageUnifiedMemory/README.md) |
| `python/1_GettingStarted/copyImageArraytoGPU` | [README](samples/python/1_GettingStarted/copyImageArraytoGPU/README.md) |
| `python/1_GettingStarted/deviceQuery` | [README](samples/python/1_GettingStarted/deviceQuery/README.md) |
| `python/1_GettingStarted/kernelNsysProfile` | [README](samples/python/1_GettingStarted/kernelNsysProfile/README.md) |
| `python/1_GettingStarted/numpyVsCupy` | [README](samples/python/1_GettingStarted/numpyVsCupy/README.md) |
| `python/1_GettingStarted/simplePrint` | [README](samples/python/1_GettingStarted/simplePrint/README.md) |
| `python/1_GettingStarted/systemInfo` | [README](samples/python/1_GettingStarted/systemInfo/README.md) |
| `python/1_GettingStarted/vectorAdd` | [README](samples/python/1_GettingStarted/vectorAdd/README.md) |
| `python/2_CoreConcepts/binarySearch` | [README](samples/python/2_CoreConcepts/binarySearch/README.md) |
| `python/2_CoreConcepts/blockwiseSum` | [README](samples/python/2_CoreConcepts/blockwiseSum/README.md) |
| `python/2_CoreConcepts/cudaComputeLambdas` | [README](samples/python/2_CoreConcepts/cudaComputeLambdas/README.md) |
| `python/2_CoreConcepts/cudaGraphs` | [README](samples/python/2_CoreConcepts/cudaGraphs/README.md) |
| `python/2_CoreConcepts/fftSignalAnalysis` | [README](samples/python/2_CoreConcepts/fftSignalAnalysis/README.md) |
| `python/2_CoreConcepts/greenContext` | [README](samples/python/2_CoreConcepts/greenContext/README.md) |
| `python/2_CoreConcepts/jitLtoLinking` | [README](samples/python/2_CoreConcepts/jitLtoLinking/README.md) |
| `python/2_CoreConcepts/launchConfigTuning` | [README](samples/python/2_CoreConcepts/launchConfigTuning/README.md) |
| `python/2_CoreConcepts/matrixMulSharedMem` | [README](samples/python/2_CoreConcepts/matrixMulSharedMem/README.md) |
| `python/2_CoreConcepts/memoryResources` | [README](samples/python/2_CoreConcepts/memoryResources/README.md) |
| `python/2_CoreConcepts/pageRank` | [README](samples/python/2_CoreConcepts/pageRank/README.md) |
| `python/2_CoreConcepts/parallelHistogram` | [README](samples/python/2_CoreConcepts/parallelHistogram/README.md) |
| `python/2_CoreConcepts/parallelReduction` | [README](samples/python/2_CoreConcepts/parallelReduction/README.md) |
| `python/2_CoreConcepts/persistentProgramCache` | [README](samples/python/2_CoreConcepts/persistentProgramCache/README.md) |
| `python/2_CoreConcepts/prefixSum` | [README](samples/python/2_CoreConcepts/prefixSum/README.md) |
| `python/2_CoreConcepts/processCheckpoint` | [README](samples/python/2_CoreConcepts/processCheckpoint/README.md) |
| `python/2_CoreConcepts/reduction` | [README](samples/python/2_CoreConcepts/reduction/README.md) |
| `python/2_CoreConcepts/reductionMultiBlockCG` | [README](samples/python/2_CoreConcepts/reductionMultiBlockCG/README.md) |
| `python/2_CoreConcepts/simpleZeroCopy` | [README](samples/python/2_CoreConcepts/simpleZeroCopy/README.md) |
| `python/2_CoreConcepts/streamingCopyComputeOverlap` | [README](samples/python/2_CoreConcepts/streamingCopyComputeOverlap/README.md) |
| `python/2_CoreConcepts/tmaTensorMap` | [README](samples/python/2_CoreConcepts/tmaTensorMap/README.md) |
| `python/3_FrameworkInterop/customPyTorchKernel` | [README](samples/python/3_FrameworkInterop/customPyTorchKernel/README.md) |
| `python/3_FrameworkInterop/customTensorFlowKernel` | [README](samples/python/3_FrameworkInterop/customTensorFlowKernel/README.md) |
| `python/4_DistributedComputing/ipcMemoryPool` | [README](samples/python/4_DistributedComputing/ipcMemoryPool/README.md) |
| `python/4_DistributedComputing/multiGPUGradientAverage` | [README](samples/python/4_DistributedComputing/multiGPUGradientAverage/README.md) |
| `python/4_DistributedComputing/simpleP2P` | [README](samples/python/4_DistributedComputing/simpleP2P/README.md) |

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

![CUDA Samples Bazel](asserts/cuda-samples-bazel.png)

# CUDA Samples Bazel Build

A Bazel-buildable collection of CUDA C++ and CUDA Python samples.

This repository contains Starlark CUDA build rules for Bazel alongside sample implementations.

## Repository Layout

```text
.
├── asserts/                 Shared images and other sample assets
├── samples/
│   ├── cpp/                 CUDA C++ samples
│   │   ├── 0_Introduction/  CUDA basics, APIs, memory, streams, and interop
│   │   ├── 1_Utilities/     Device and system query tools
│   │   ├── 2_Concepts_and_Techniques/  Algorithms and programming techniques
│   │   ├── 3_CUDA_Features/ CUDA language, execution, memory, and hardware features
│   │   ├── 4_CUDA_Libraries/ CUDA libraries and integrations
│   │   ├── 5_Domain_Specific/ Scientific, image, simulation, and graphics workloads
│   │   ├── 6_Performance/   Performance-oriented examples
│   │   ├── 7_libNVVM/       NVVM IR and libNVVM examples
│   │   ├── 8_Platform_Specific/
│   │   │   └── Tegra/       Tegra graphics, NvSci, and DLA integrations
│   │   ├── 9_CUDA_Tile/     CUDA Tile programming examples
│   │   └── 10_Safety/       CUDA Safety Toolkit examples
│   └── python/              CUDA Python samples
│       ├── 1_GettingStarted/      Introductory Python CUDA samples
│       ├── 2_CoreConcepts/        Core CUDA Python algorithms and APIs
│       ├── 3_FrameworkInterop/    PyTorch and TensorFlow interoperability
│       ├── 4_DistributedComputing/ Multi-process and multi-GPU samples
│       └── Utilities/             Shared Python helpers
├── MODULE.bazel             Bazel module dependencies
├── MODULE.bazel.lock        Resolved Bazel module versions
├── WORKSPACE                Bazel workspace configuration
├── LICENSE                  Repository license
├── CODEOWNERS               Code ownership rules
├── renovate.json            Dependency update configuration
└── README.md                Repository guide and sample catalog
```

Each case directory contains its implementation, `BUILD.bazel`, and a `README.md`. The catalog below gives a short description of each case and links to its README for details, requirements, and build/run instructions.

C++ samples use `<name>_demo.cpp` for the entry point and `<name>.cu` / `<name>.h` for CUDA implementation and interface. Python samples use `<name>_demo.cpp` as a Bazel-built launcher for `<name>.py`; set `PYTHON` to the interpreter with that sample's dependencies installed.

## Sample Catalog

### `samples/cpp/0_Introduction/`

Fundamental CUDA concepts, runtime and driver APIs, memory, streams, and interoperability.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `UnifiedMemoryStreams/` | Four CPU threads consume managed-memory matrix-vector tasks. | [README](samples/cpp/0_Introduction/UnifiedMemoryStreams/README.md) |
| `asyncAPI/` | This sample demonstrates the use of CUDA events and asynchronous APIs. | [README](samples/cpp/0_Introduction/asyncAPI/README.md) |
| `clock/` | Each of 64 CUDA blocks reduces 512 values to their minimum using CUB and measures its own elapsed cycles with clock64(). | [README](samples/cpp/0_Introduction/clock/README.md) |
| `cudaOpenMP/` | OpenMP workers assign a distinct slice of host data to each CUDA device, increment its values on that device, and copy the slice back. | [README](samples/cpp/0_Introduction/cudaOpenMP/README.md) |
| `fp16ScalarProduct/` | Two CUDA kernels compute the same dot product using half2 arithmetic: one uses native operators, the other uses half-precision intrinsics. | [README](samples/cpp/0_Introduction/fp16ScalarProduct/README.md) |
| `matrixMul/` | This example multiplies matrices using CUDA shared-memory tiles and CUDA events to measure kernel time. | [README](samples/cpp/0_Introduction/matrixMul/README.md) |
| `matrixMulDrv/` | The Driver API loads a PTX module and selects an 8, 16 or 32 element tile using the occupancy API, as in the original sample. | [README](samples/cpp/0_Introduction/matrixMulDrv/README.md) |
| `matrixMulDynlinkJIT/` | The program dynamically loads libcuda.so.1 with dlopen and resolves the Driver API functions. | [README](samples/cpp/0_Introduction/matrixMulDynlinkJIT/README.md) |
| `simpleAWBarrier/` | A cooperative CUDA kernel computes a dot product using block-scoped cuda::barrier arrive/wait synchronization and grid-wide cooperative... | [README](samples/cpp/0_Introduction/simpleAWBarrier/README.md) |
| `simpleAssert/` | This example launches 64 threads that assert their global index is less than 60. | [README](samples/cpp/0_Introduction/simpleAssert/README.md) |
| `simpleAtomicIntrinsics/` | Contending threads update ten slots using add, maximum and compare-and-swap. | [README](samples/cpp/0_Introduction/simpleAtomicIntrinsics/README.md) |
| `simpleAttributes/` | A CUDA stream access-policy window marks one input buffer as persisting in L2. | [README](samples/cpp/0_Introduction/simpleAttributes/README.md) |
| `simpleCUDA2GL/` | Creates an X11/GLX window and CUDA-registered OpenGL pixel buffer. | [README](samples/cpp/0_Introduction/simpleCUDA2GL/README.md) |
| `simpleCallback/` | A worker thread initializes pinned host memory and enqueues a host-to-device copy, an increment kernel, a device-to-host copy and a host... | [README](samples/cpp/0_Introduction/simpleCallback/README.md) |
| `simpleCooperativeGroups/` | One 64-thread block uses cooperative groups to reduce its thread ranks, then partitions into four 16-thread tiles and reduces the ranks... | [README](samples/cpp/0_Introduction/simpleCooperativeGroups/README.md) |
| `simpleCubemapTexture/` | Six 64x64 faces are stored in a CUDA cubemap array. | [README](samples/cpp/0_Introduction/simpleCubemapTexture/README.md) |
| `simpleDrvRuntime/` | This example mixes the CUDA Driver and Runtime APIs in one context. | [README](samples/cpp/0_Introduction/simpleDrvRuntime/README.md) |
| `simpleIPC/` | The parent allocates a buffer and an interprocess event on each selected mutually peer-accessible GPU. | [README](samples/cpp/0_Introduction/simpleIPC/README.md) |
| `simpleLayeredTexture/` | A five-layer 512x512 CUDA array is sampled using a layered 2D texture object with normalized coordinates and linear filtering. | [README](samples/cpp/0_Introduction/simpleLayeredTexture/README.md) |
| `simpleMPI/` | The root rank generates inputs and scatters them to all ranks. | [README](samples/cpp/0_Introduction/simpleMPI/README.md) |
| `simpleMultiCopy/` | Ten distinct frames are processed using one stream and then four streams. | [README](samples/cpp/0_Introduction/simpleMultiCopy/README.md) |
| `simpleMultiGPU/` | The input is partitioned across CUDA devices. | [README](samples/cpp/0_Introduction/simpleMultiGPU/README.md) |
| `simpleP2P/` | Finds a mutually accessible pair of UVA GPUs, enables peer access in both directions, copies data back and forth using... | [README](samples/cpp/0_Introduction/simpleP2P/README.md) |
| `simplePitchLinearTexture/` | Two texture objects, one backed by pitched device memory and the other by a CUDA array, apply the same wrapped 2D shift. | [README](samples/cpp/0_Introduction/simplePitchLinearTexture/README.md) |
| `simplePrintf/` | This example uses device-side printf from a two-dimensional grid of three-dimensional blocks. | [README](samples/cpp/0_Introduction/simplePrintf/README.md) |
| `simpleStreams/` | The same vector is squared first in one stream and then across four nonblocking streams using pinned host memory and asynchronous copies. | [README](samples/cpp/0_Introduction/simpleStreams/README.md) |
| `simpleSurfaceWrite/` | A kernel writes a generated image to a CUDA surface. | [README](samples/cpp/0_Introduction/simpleSurfaceWrite/README.md) |
| `simpleTexture/` | Rotates a PGM image by 0.5 radians using a CUDA 2D array and normalized, wrap-addressed, linearly filtered texture fetches. | [README](samples/cpp/0_Introduction/simpleTexture/README.md) |
| `simpleTexture3D/` | Loads NVIDIA's 32x32x32 Bucky volume, creates a CUDA 3D texture and renders slices into a CUDA-registered OpenGL pixel buffer displayed... | [README](samples/cpp/0_Introduction/simpleTexture3D/README.md) |
| `simpleTextureDrv/` | The Driver API loads a PTX module, copies a PGM image into a CUDA array, creates a normalized, wrap-addressed, linearly filtered texture... | [README](samples/cpp/0_Introduction/simpleTextureDrv/README.md) |
| `simpleVoteIntrinsics/` | Four warps exercise anysync and allsync using all-false, mixed and all-true inputs. | [README](samples/cpp/0_Introduction/simpleVoteIntrinsics/README.md) |
| `simpleZeroCopy/` | The kernel adds vectors directly through GPU mappings of pinned host memory, without explicit host-device copies. | [README](samples/cpp/0_Introduction/simpleZeroCopy/README.md) |
| `systemWideAtomics/` | CPU and GPU use system-scope atomics on one managed-memory buffer, exercising add, exchange, min/max, increment/decrement,... | [README](samples/cpp/0_Introduction/systemWideAtomics/README.md) |
| `vectorAdd/` | This sample adds two vectors using CUDA Unified Memory and verifies every GPU result against a CPU calculation. | [README](samples/cpp/0_Introduction/vectorAdd/README.md) |
| `vectorAddDrv/` | The Driver API loads a separately compiled PTX module, allocates device buffers, copies inputs, launches VecAddkernel and checks every... | [README](samples/cpp/0_Introduction/vectorAddDrv/README.md) |
| `vectorAddMMAP/` | The Driver API reserves contiguous virtual address ranges, creates and maps granularity-aligned physical stripes across the accessible... | [README](samples/cpp/0_Introduction/vectorAddMMAP/README.md) |
| `vectorAdd_nvrtc/` | NVRTC compiles the kernel from the .cu source at runtime to a CUBIN targeting device 0. | [README](samples/cpp/0_Introduction/vectorAdd_nvrtc/README.md) |

### `samples/cpp/1_Utilities/`

Tools for querying CUDA devices, device properties, and system topology.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `deviceQuery/` | Enumerates CUDA devices through the Runtime API and reports runtime/driver versions, compute capability, memory and texture limits,... | [README](samples/cpp/1_Utilities/deviceQuery/README.md) |
| `deviceQueryDrv/` | Enumerates CUDA devices using the CUDA Driver API and reports driver version, compute capability, memory/texture limits, execution... | [README](samples/cpp/1_Utilities/deviceQueryDrv/README.md) |
| `topologyQuery/` | Queries every directed GPU-to-GPU pair for peer access, peer performance rank and native atomic support, then reports native GPU-to-host... | [README](samples/cpp/1_Utilities/topologyQuery/README.md) |

### `samples/cpp/2_Concepts_and_Techniques/`

Parallel algorithms, synchronization, memory techniques, graphics interop, and numerical methods.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `EGLStream_CUDA_CrossGPU/` | This target currently checks EGL initialization, CUDA device count, and -crossdev's two-device prerequisite. | [README](samples/cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/README.md) |
| `EGLStream_CUDA_Interop/` | Creates an EGLStream, connects CUDA as both producer and consumer, transfers a pitched RGBA frame through the stream, and verifies the... | [README](samples/cpp/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/README.md) |
| `FunctionPointers/` | Demonstrates CUDA device function pointers with Sobel and box neighborhood filters on synthetic monochrome data. | [README](samples/cpp/2_Concepts_and_Techniques/FunctionPointers/README.md) |
| `MC_EstimatePiInlineP/` | Monte Carlo estimation of pi using inline pseudo-random numbers. | [README](samples/cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineP/README.md) |
| `MC_EstimatePiInlineQ/` | Monte Carlo estimation of pi using inline quasi-random radical-inverse numbers. | [README](samples/cpp/2_Concepts_and_Techniques/MC_EstimatePiInlineQ/README.md) |
| `MC_EstimatePiP/` | Monte Carlo estimation of pi using batch pseudo-random numbers. | [README](samples/cpp/2_Concepts_and_Techniques/MC_EstimatePiP/README.md) |
| `MC_EstimatePiQ/` | Monte Carlo estimation of pi using batch quasi-random Sobol numbers. | [README](samples/cpp/2_Concepts_and_Techniques/MC_EstimatePiQ/README.md) |
| `MC_SingleAsianOptionP/` | Monte Carlo prices a single arithmetic-average European Asian call option with inline cuRAND pseudorandom path generation. | [README](samples/cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/README.md) |
| `boxFilter/` | Runs a CUDA 7x7 iterative box filter twice on synthetic RGBA-compatible grayscale data and validates the second pass against a CPU... | [README](samples/cpp/2_Concepts_and_Techniques/boxFilter/README.md) |
| `convolutionSeparable/` | Runs separable row and column Gaussian-kernel convolution on synthetic float data. | [README](samples/cpp/2_Concepts_and_Techniques/convolutionSeparable/README.md) |
| `convolutionTexture/` | Demonstrates a texture-based separable 2D convolution using CUDA texture objects, followed by CPU reference validation. | [README](samples/cpp/2_Concepts_and_Techniques/convolutionTexture/README.md) |
| `dct8x8/` | Demonstrates 8x8 forward DCT blocks on synthetic image data and validates against a CPU cosine implementation. | [README](samples/cpp/2_Concepts_and_Techniques/dct8x8/README.md) |
| `eigenvalues/` | Computes eigenvalues of a symmetric tridiagonal matrix with a CUDA bisection kernel. | [README](samples/cpp/2_Concepts_and_Techniques/eigenvalues/README.md) |
| `histogram/` | Demonstrates CUDA 64-bin and 256-bin histograms on one MiByte of synthetic bytes, with CPU validation. | [README](samples/cpp/2_Concepts_and_Techniques/histogram/README.md) |
| `imageDenoising/` | Headless CUDA implementation of adaptive KNN-style image denoising. | [README](samples/cpp/2_Concepts_and_Techniques/imageDenoising/README.md) |
| `inlinePTX/` | Demonstrates reading the current warp lane ID with inline PTX and validates lane IDs against elemID % 32. | [README](samples/cpp/2_Concepts_and_Techniques/inlinePTX/README.md) |
| `interval/` | GPU interval-root search for each of 65,536 equations of the form (x-1)^2 + alphax = 0. | [README](samples/cpp/2_Concepts_and_Techniques/interval/README.md) |
| `particles/` | This headless CUDA port advances particles under gravity, damping, and reflecting simulation-box boundaries, then computes each... | [README](samples/cpp/2_Concepts_and_Techniques/particles/README.md) |
| `radixSortThrust/` | Uses Thrust device vectors and sortbykey to verify a deterministic key/value radix sort. | [README](samples/cpp/2_Concepts_and_Techniques/radixSortThrust/README.md) |
| `reduction/` | Demonstrates parallel sum reduction with shared memory and warp shuffle intrinsics, followed by a CPU final sum of per-block partial... | [README](samples/cpp/2_Concepts_and_Techniques/reduction/README.md) |
| `reductionMultiBlockCG/` | Demonstrates one-pass reduction using a cooperative kernel grid. | [README](samples/cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/README.md) |
| `scalarProd/` | Computes scalar products for 256 pairs of 4096-element vectors and compares GPU results with a CPU reference. | [README](samples/cpp/2_Concepts_and_Techniques/scalarProd/README.md) |
| `scan/` | Demonstrates an exclusive parallel prefix sum. | [README](samples/cpp/2_Concepts_and_Techniques/scan/README.md) |
| `segmentationTreeThrust/` | Builds a hierarchical image segmentation using Boruvka's minimum-spanning-tree algorithm on a 4-connected pixel graph, with CUDA kernels... | [README](samples/cpp/2_Concepts_and_Techniques/segmentationTreeThrust/README.md) |
| `shfl_scan/` | Demonstrates exclusive prefix scan using shflupsync, including warp-level and block-level shuffle scans. | [README](samples/cpp/2_Concepts_and_Techniques/shfl_scan/README.md) |
| `sortingNetworks/` | Demonstrates a GPU bitonic sorting network that keeps keys and values together. | [README](samples/cpp/2_Concepts_and_Techniques/sortingNetworks/README.md) |
| `streamOrderedAllocation/` | Demonstrates CUDA stream-ordered allocation with cudaMallocAsync, cudaFreeAsync, and memory-pool release-threshold configuration. | [README](samples/cpp/2_Concepts_and_Techniques/streamOrderedAllocation/README.md) |
| `streamOrderedAllocationIPC/` | This Linux-only sample creates a POSIX-shareable CUDA memory pool, allocates device memory from it, and transfers the pool handle and... | [README](samples/cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/README.md) |
| `streamOrderedAllocationP2P/` | Demonstrates peer-to-peer access to stream-ordered allocations. | [README](samples/cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/README.md) |
| `threadFenceReduction/` | Demonstrates single-pass reduction using threadfence, atomic block retirement, and a final block that combines all partial sums. | [README](samples/cpp/2_Concepts_and_Techniques/threadFenceReduction/README.md) |
| `threadMigration/` | Demonstrates independent host threads attaching to CUDA device contexts and launching the same kernel. | [README](samples/cpp/2_Concepts_and_Techniques/threadMigration/README.md) |

### `samples/cpp/3_CUDA_Features/`

CUDA language and hardware features including graphs, tensor cores, memory, and execution models.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `StreamPriorities/` | Creates low- and high-priority CUDA streams, runs independent device copies in both, and checks each result. | [README](samples/cpp/3_CUDA_Features/StreamPriorities/README.md) |
| `bf16TensorCoreGemm/` | This focused demo multiplies small bfloat16 matrices with CUDA WMMA, accumulates in FP32, and compares every GPU result against a host... | [README](samples/cpp/3_CUDA_Features/bf16TensorCoreGemm/README.md) |
| `binaryPartitionCG/` | Splits each active warp into odd/even Cooperative Groups with binarypartition, reduces each subgroup, and combines subgroup counts/sums... | [README](samples/cpp/3_CUDA_Features/binaryPartitionCG/README.md) |
| `bindlessTexture/` | This headless test creates three CUDA mipmapped arrays, builds their mip levels with surface writes, stores texture-object handles in a... | [README](samples/cpp/3_CUDA_Features/bindlessTexture/README.md) |
| `cdpAdvancedQuicksort/` | This variant uses median-of-three pivots and a three-way partition, which collapses equal keys into one partition instead of repeatedly... | [README](samples/cpp/3_CUDA_Features/cdpAdvancedQuicksort/README.md) |
| `cdpBezierTessellation/` | A parent kernel measures the control-point deviation of each quadratic Bezier curve and chooses a bounded number of segments. | [README](samples/cpp/3_CUDA_Features/cdpBezierTessellation/README.md) |
| `cdpQuadtree/` | The root node partitions deterministic 2-D points into four quadrant ranges, writes the reordered points into a ping-pong buffer, and... | [README](samples/cpp/3_CUDA_Features/cdpQuadtree/README.md) |
| `cdpSimplePrint/` | The host starts one CUDA block. | [README](samples/cpp/3_CUDA_Features/cdpSimplePrint/README.md) |
| `cdpSimpleQuicksort/` | The host seeds an array containing duplicates and launches a device-side quicksort. | [README](samples/cpp/3_CUDA_Features/cdpSimpleQuicksort/README.md) |
| `cftUnicastPut/` | The upstream sample uses CUDA Compute Fabric Transport logical endpoints to exchange payloads between Blackwell-or-newer NVLink GPUs. | [README](samples/cpp/3_CUDA_Features/cftUnicastPut/README.md) |
| `cudaCompressibleMemory/` | The sample reserves virtual address ranges with the Driver API, maps generic compression-backed allocations, and runs a vector SAXPY... | [README](samples/cpp/3_CUDA_Features/cudaCompressibleMemory/README.md) |
| `cudaTensorCoreGemm/` | This compact example uses CUDA WMMA to multiply FP16 input matrices and accumulate their products in FP32, then checks the result... | [README](samples/cpp/3_CUDA_Features/cudaTensorCoreGemm/README.md) |
| `dmabufInterop/` | On Linux, this test exports a page-aligned CUDA-pinned host allocation as a dma-buf, imports it as CUDA external memory, and checks a... | [README](samples/cpp/3_CUDA_Features/dmabufInterop/README.md) |
| `dmmaTensorCoreGemm/` | This small CUDA WMMA demo performs double-precision matrix multiplication using the FP64 accumulator/input fragments and checks each... | [README](samples/cpp/3_CUDA_Features/dmmaTensorCoreGemm/README.md) |
| `globalToShmemAsyncCopy/` | Copies a tile from global memory into shared memory with cuda::memcpyasync and a CUDA pipeline, consumes the tile on the GPU, and... | [README](samples/cpp/3_CUDA_Features/globalToShmemAsyncCopy/README.md) |
| `graphConditionalNodes/` | Builds a CUDA graph with an IF conditional node. | [README](samples/cpp/3_CUDA_Features/graphConditionalNodes/README.md) |
| `graphMemoryFootprint/` | Uses sequential graph allocation/free nodes to reuse one virtual address, queries the CUDA graph-memory footprint, and validates the... | [README](samples/cpp/3_CUDA_Features/graphMemoryFootprint/README.md) |
| `graphMemoryNodes/` | Builds a CUDA graph explicitly with graph memory allocation/free nodes and kernel and copy nodes. | [README](samples/cpp/3_CUDA_Features/graphMemoryNodes/README.md) |
| `immaTensorCoreGemm/` | This focused CUDA WMMA example multiplies unsigned 8-bit matrices, accumulates exactly in signed 32-bit integers, and compares the... | [README](samples/cpp/3_CUDA_Features/immaTensorCoreGemm/README.md) |
| `jacobiCudaGraphs/` | Uses both cudaGraphExecKernelNodeSetParams and cudaGraphExecUpdate to update an instantiated Jacobi graph while alternating ping-pong... | [README](samples/cpp/3_CUDA_Features/jacobiCudaGraphs/README.md) |
| `localityDomains/` | Demonstrates CUDA Runtime locality-domain discovery, SM resource partitioning, green contexts/streams, locality-specific memory pools,... | [README](samples/cpp/3_CUDA_Features/localityDomains/README.md) |
| `localityDomainsDrv/` | Demonstrates the CUDA Driver API equivalents of locality-domain discovery, green-context SM partitioning, locality-specific... | [README](samples/cpp/3_CUDA_Features/localityDomainsDrv/README.md) |
| `memMapIPCDrv/` | The parent creates a device-pinned VMM allocation, maps it locally, and exports it as a POSIX file descriptor. | [README](samples/cpp/3_CUDA_Features/memMapIPCDrv/README.md) |
| `newdelete/` | The CUDA kernels allocate a polymorphic vector on the device heap, populate it from one thread per block, consume its entries... | [README](samples/cpp/3_CUDA_Features/newdelete/README.md) |
| `ptxjit/` | The sample passes PTX text to the CUDA Driver linker at runtime, loads the generated module, and launches its kernel through the Driver API. | [README](samples/cpp/3_CUDA_Features/ptxjit/README.md) |
| `simpleCudaGraphs/` | Runs the same sequence of GPU operations using both explicit CUDA graph nodes and stream capture. | [README](samples/cpp/3_CUDA_Features/simpleCudaGraphs/README.md) |
| `tf32TensorCoreGemm/` | This example feeds FP32 matrices to CUDA's TF32 WMMA fragments, explicitly rounds fragment values to TF32, accumulates in FP32, and... | [README](samples/cpp/3_CUDA_Features/tf32TensorCoreGemm/README.md) |
| `warpAggregatedAtomicsCG/` | Uses Cooperative Groups to aggregate atomics within active warp subsets: positive-value filtering, labeled-partition bucket counters,... | [README](samples/cpp/3_CUDA_Features/warpAggregatedAtomicsCG/README.md) |

### `samples/cpp/4_CUDA_Libraries/`

Examples using CUDA libraries and library integrations.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `conjugateGradientCudaGraphs/` | This adapted sample solves a deterministic symmetric positive-definite tridiagonal system with conjugate gradients. | [README](samples/cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/README.md) |
| `conjugateGradientMultiBlockCG/` | This deterministic conjugate-gradient example uses Unified Memory and a cooperative multi-block kernel. | [README](samples/cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/README.md) |
| `conjugateGradientMultiDeviceCG/` | This sample adapts the upstream Unified Memory / Multi-Device Cooperative Groups solver to a fixed, reproducible SPD tridiagonal system. | [README](samples/cpp/4_CUDA_Libraries/conjugateGradientMultiDeviceCG/README.md) |
| `cubDeviceFind/` | Demonstrates CCCL 3.3's device-wide cub::DeviceFind::FindIf, LowerBound, and UpperBound algorithms. | [README](samples/cpp/4_CUDA_Libraries/cubDeviceFind/README.md) |
| `cubDeviceSegmentedScan/` | Shows device-wide exclusive segmented summation and inclusive segmented maximum using CCCL 3.3's cub::DeviceSegmentedScan API. | [README](samples/cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/README.md) |
| `cubDeviceTransform/` | Demonstrates CCCL 3.3's N-input/M-output cub::DeviceTransform operation: three inputs to one output (including a counting iterator), and... | [README](samples/cpp/4_CUDA_Libraries/cubDeviceTransform/README.md) |
| `cudaNvSci/` | The upstream sample imports NvSciBuf image buffers and NvSciSync synchronization objects into CUDA, then runs image rotation and... | [README](samples/cpp/4_CUDA_Libraries/cudaNvSci/README.md) |
| `jitLto/` | Adapted from the upstream jitLto SAXPY example. | [README](samples/cpp/4_CUDA_Libraries/jitLto/README.md) |
| `libcuxxMdspan/` | Demonstrates CCCL/libcu++ multidimensional views: a cuda::devicemdspan describes a device matrix, and cuda::sharedmemorymdspan... | [README](samples/cpp/4_CUDA_Libraries/libcuxxMdspan/README.md) |
| `libcuxxRandom/` | Uses CCCL/libcu++ random engines and distributions on the GPU: cuda::pcg64 with uniform, normal, Poisson, and Bernoulli distributions,... | [README](samples/cpp/4_CUDA_Libraries/libcuxxRandom/README.md) |
| `lineOfSight/` | Computes visibility along a ray over a deterministic height field. | [README](samples/cpp/4_CUDA_Libraries/lineOfSight/README.md) |
| `oceanFFT/` | This headless adaptation retains the upstream ocean sample's Phillips-style wave spectrum, time-dependent dispersion, cuFFT inverse... | [README](samples/cpp/4_CUDA_Libraries/oceanFFT/README.md) |
| `randomFog/` | A headless port of the upstream CURAND random-fog sample. | [README](samples/cpp/4_CUDA_Libraries/randomFog/README.md) |

### `samples/cpp/5_Domain_Specific/`

CUDA applications across scientific computing, imaging, simulation, and graphics.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `BlackScholes/` | Evaluates European call and put prices on the GPU using the Black–Scholes formula. | [README](samples/cpp/5_Domain_Specific/BlackScholes/README.md) |
| `FDTD3d/` | This headless demonstration advances a small scalar 3D field with a six-neighbor finite-difference stencil. | [README](samples/cpp/5_Domain_Specific/FDTD3d/README.md) |
| `HSOpticalFlow/` | This compact CUDA implementation computes local least-squares image motion from a deterministic pair of small synthetic frames. | [README](samples/cpp/5_Domain_Specific/HSOpticalFlow/README.md) |
| `Mandelbrot/` | The sample computes escape counts for a 64×48 region of the Mandelbrot set. | [README](samples/cpp/5_Domain_Specific/Mandelbrot/README.md) |
| `MonteCarloMultiGPU/` | Prices a European call with Monte Carlo paths distributed across all visible CUDA devices. | [README](samples/cpp/5_Domain_Specific/MonteCarloMultiGPU/README.md) |
| `NV12toBGRandResize/` | Convert packed NV12 luma/chroma data to planar BGR while resizing with nearest-neighbor sampling. | [README](samples/cpp/5_Domain_Specific/NV12toBGRandResize/README.md) |
| `SobelFilter/` | Apply the 3×3 Sobel operator to a synthetic 8-bit grayscale image. | [README](samples/cpp/5_Domain_Specific/SobelFilter/README.md) |
| `SobolQRNG/` | Generates a deterministic, 32-bit Sobol low-discrepancy sequence on CUDA. | [README](samples/cpp/5_Domain_Specific/SobolQRNG/README.md) |
| `bicubicTexture/` | Resize a synthetic floating-point image with the cubic B-spline basis used by the CUDA texture sample. | [README](samples/cpp/5_Domain_Specific/bicubicTexture/README.md) |
| `bilateralFilter/` | Apply a radius-2 grayscale bilateral filter to synthetic data using spatial and range Gaussian weights. | [README](samples/cpp/5_Domain_Specific/bilateralFilter/README.md) |
| `binomialOptions/` | Prices European call options by rolling back a 2,048-step Cox–Ross–Rubinstein binomial tree. | [README](samples/cpp/5_Domain_Specific/binomialOptions/README.md) |
| `convolutionFFT2D/` | Perform a two-dimensional circular convolution using CUFFT complex transforms and pointwise spectral multiplication. | [README](samples/cpp/5_Domain_Specific/convolutionFFT2D/README.md) |
| `dwtHaar1D/` | Compute five levels of orthonormal Haar approximation/detail coefficients for a power-of-two signal. | [README](samples/cpp/5_Domain_Specific/dwtHaar1D/README.md) |
| `dxtc/` | Encode each 4×4 synthetic RGB block into an eight-byte DXT1 color block. | [README](samples/cpp/5_Domain_Specific/dxtc/README.md) |
| `fastWalshTransform/` | Compute an unnormalized, naturally ordered Walsh–Hadamard transform using iterative CUDA butterflies. | [README](samples/cpp/5_Domain_Specific/fastWalshTransform/README.md) |
| `fluidsGL/` | A headless CUDA fluid step: periodic semi-Lagrangian velocity advection, cuFFT-based spectral diffusion and incompressibility... | [README](samples/cpp/5_Domain_Specific/fluidsGL/README.md) |
| `marchingCubes/` | This deterministic CUDA workload extracts a synthetic spherical isosurface from a compact grid. | [README](samples/cpp/5_Domain_Specific/marchingCubes/README.md) |
| `nbody/` | This sample advances a small deterministic collection of bodies by one all-pairs gravitational step. | [README](samples/cpp/5_Domain_Specific/nbody/README.md) |
| `postProcessGL/` | Runs the upstream-style disc convolution and highlight enhancement on a synthetic RGB image and compares every channel with a CPU... | [README](samples/cpp/5_Domain_Specific/postProcessGL/README.md) |
| `quasirandomGenerator/` | Generates three dimensions of the NVIDIA sample's 31-bit Niederreiter low-discrepancy sequence and transforms it with Moro's... | [README](samples/cpp/5_Domain_Specific/quasirandomGenerator/README.md) |
| `recursiveGaussian/` | Apply separable order-zero Deriche recursive Gaussian passes to a synthetic grayscale image, with clamped edge initialization. | [README](samples/cpp/5_Domain_Specific/recursiveGaussian/README.md) |
| `simpleD3D11/` | Direct3D 11 external-memory and keyed-mutex interoperability requires Windows and D3D11; this headless build does not provide that... | [README](samples/cpp/5_Domain_Specific/simpleD3D11/README.md) |
| `simpleD3D11Texture/` | Direct3D 11 2D, 3D, and cube texture interoperability requires Windows and D3D11; this headless build does not provide that platform... | [README](samples/cpp/5_Domain_Specific/simpleD3D11Texture/README.md) |
| `simpleD3D12/` | Direct3D 12 external-memory and fence interoperability requires Windows and D3D12; this headless build does not provide that platform... | [README](samples/cpp/5_Domain_Specific/simpleD3D12/README.md) |
| `simpleGL/` | CUDA/OpenGL vertex-buffer interoperability requires an OpenGL context and freeglut; this headless build does not provide window integration. | [README](samples/cpp/5_Domain_Specific/simpleGL/README.md) |
| `simpleVulkan/` | Vulkan/CUDA external vertex-buffer and semaphore interoperability requires Vulkan window integration (including GLFW), which this... | [README](samples/cpp/5_Domain_Specific/simpleVulkan/README.md) |
| `simpleVulkanMMAP/` | Vulkan/CUDA virtual-memory export and semaphore interoperability requires Vulkan window integration (including GLFW), which this... | [README](samples/cpp/5_Domain_Specific/simpleVulkanMMAP/README.md) |
| `smokeParticles/` | Runs a headless particle integration step with age, gravity, procedural noise, damping and Thrust depth sorting. | [README](samples/cpp/5_Domain_Specific/smokeParticles/README.md) |
| `stereoDisparity/` | Estimate grayscale disparity by searching a compact range of horizontal shifts and minimizing 3×3 sum-of-absolute-differences costs. | [README](samples/cpp/5_Domain_Specific/stereoDisparity/README.md) |
| `volumeFiltering/` | The demo applies a normalized 3×3×3 box filter to a deterministic 10³ scalar volume. | [README](samples/cpp/5_Domain_Specific/volumeFiltering/README.md) |
| `volumeRender/` | This deterministic demonstration ray marches orthographic rays through a small synthetic 16³ scalar volume. | [README](samples/cpp/5_Domain_Specific/volumeRender/README.md) |
| `vulkanImageCUDA/` | Vulkan/CUDA external image and semaphore interoperability requires Vulkan window integration (including GLFW), which this headless build... | [README](samples/cpp/5_Domain_Specific/vulkanImageCUDA/README.md) |

### `samples/cpp/6_Performance/`

Examples focused on CUDA performance behavior and optimization techniques.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `LargeKernelParameter/` | This sample compares two CUDA 12.1+ kernel-argument paths: a 4 KiB argument combined with constant-memory data, and a 32,000-byte... | [README](samples/cpp/6_Performance/LargeKernelParameter/README.md) |
| `UnifiedMemoryPerf/` | This compact matrix-multiplication workload compares the eight memory paths from the upstream sample: managed memory with... | [README](samples/cpp/6_Performance/UnifiedMemoryPerf/README.md) |
| `alignedTypes/` | This sample copies deterministic arrays of scalar and aggregate types on the GPU. | [README](samples/cpp/6_Performance/alignedTypes/README.md) |
| `cudaGraphsPerfScaling/` | This headless benchmark captures graphs containing 1, 4, 16, 64, and 256 increment kernels. | [README](samples/cpp/6_Performance/cudaGraphsPerfScaling/README.md) |
| `transpose/` | The demo compares a copy baseline and four transpose kernels: naive global stores, shared-memory coalescing, padded shared-memory tiles... | [README](samples/cpp/6_Performance/transpose/README.md) |

### `samples/cpp/7_libNVVM/`

NVVM IR generation, compilation, and runtime integration examples.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `cuda-c-linking/` | This sample uses the LLVM C++ API to generate NVVM IR containing a call to an externally defined device function. | [README](samples/cpp/7_libNVVM/cuda-c-linking/README.md) |
| `cuda-shared-memory/` | The demo compiles both preserved NVIDIA NVVM IR examples with libNVVM. | [README](samples/cpp/7_libNVVM/cuda-shared-memory/README.md) |
| `device-side-launch/` | The upstream NVVM IR recursively launches a kernel at depths 0 through 3 using cudaGetParameterBufferV2 and cudaLaunchDeviceV2. | [README](samples/cpp/7_libNVVM/device-side-launch/README.md) |
| `ptxgen/` | This NVVM IR compiler verifies one or more IR modules, links the selected toolkit's libdevice bitcode, and writes generated PTX to... | [README](samples/cpp/7_libNVVM/ptxgen/README.md) |
| `simple/` | This demo compiles the preserved NVIDIA simple-gpu64.ll input to PTX through libNVVM, loads the PTX with the CUDA Driver API, launches... | [README](samples/cpp/7_libNVVM/simple/README.md) |
| `syscalls/` | This runnable demo compiles the preserved NVVM IR programs for device-side malloc/free and vprintf, then loads and launches both... | [README](samples/cpp/7_libNVVM/syscalls/README.md) |
| `uvmlite/` | The demo compiles NVIDIA's NVVM IR with libNVVM and loads the resulting PTX using the CUDA Driver API. | [README](samples/cpp/7_libNVVM/uvmlite/README.md) |

### `samples/cpp/8_Platform_Specific/Tegra/`

Tegra-specific EGL/GLES, NvSci, and DLA samples for embedded platforms.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `EGLSync_CUDAEvent_Interop/` | Exercises EGLImage/CUDA image sharing and EGLSync/CUDA event synchronization between GLES and CUDA. | [README](samples/cpp/8_Platform_Specific/Tegra/EGLSync_CUDAEvent_Interop/README.md) |
| `cuDLAErrorReporting/` | Runs a DLA loadable on a CUDA stream and demonstrates reporting asynchronous DLA hardware errors through CUDA and cudlaGetLastError. | [README](samples/cpp/8_Platform_Specific/Tegra/cuDLAErrorReporting/README.md) |
| `cuDLAHybridMode/` | Runs a DLA loadable in CUDA hybrid mode using CUDA-allocated, cuDLA-registered buffers and a CUDA stream. | [README](samples/cpp/8_Platform_Specific/Tegra/cuDLAHybridMode/README.md) |
| `cuDLALayerwiseStatsHybrid/` | Runs a DLA loadable on a CUDA stream and optionally translates its layerwise task statistics to CSV. | [README](samples/cpp/8_Platform_Specific/Tegra/cuDLALayerwiseStatsHybrid/README.md) |
| `cuDLALayerwiseStatsStandalone/` | Runs a DLA loadable with NvSciBuf and NvSciSync in standalone mode and optionally translates its layerwise task statistics to CSV. | [README](samples/cpp/8_Platform_Specific/Tegra/cuDLALayerwiseStatsStandalone/README.md) |
| `cuDLAStandaloneMode/` | Runs a DLA loadable without CUDA execution, importing NvSciBuf buffers and using NvSciSync wait/signal fences. | [README](samples/cpp/8_Platform_Specific/Tegra/cuDLAStandaloneMode/README.md) |
| `cudaNvSciBufMultiplanar/` | The NVIDIA sample reconciles two real NvSciBuf image attribute lists, allocates one block-linear Y/V/U image, imports it into CUDA... | [README](samples/cpp/8_Platform_Specific/Tegra/cudaNvSciBufMultiplanar/README.md) |
| `cudaNvSciNvMedia/` | The preserved NVIDIA implementation measures two real workflows: NvMedia 2D RGBA-to-YUV420 blitting followed by a CUDA luma-to-grayscale... | [README](samples/cpp/8_Platform_Specific/Tegra/cudaNvSciNvMedia/README.md) |
| `fluidsGLES/` | A CUDA/CUFFT two-dimensional fluid simulation renders particles through a CUDA-registered GLES buffer. | [README](samples/cpp/8_Platform_Specific/Tegra/fluidsGLES/README.md) |
| `nbody_opengles/` | All-pairs gravitational n-body simulation with CUDA and GLES particle rendering. | [README](samples/cpp/8_Platform_Specific/Tegra/nbody_opengles/README.md) |
| `simpleGLES/` | CUDA updates a registered GLES vertex buffer with a sine-wave mesh rendered in an X11 window. | [README](samples/cpp/8_Platform_Specific/Tegra/simpleGLES/README.md) |
| `simpleGLES_EGLOutput/` | CUDA updates a GLES vertex buffer and the EGLOutput/EGLStream path displays the mesh directly using DRM/KMS.... | [README](samples/cpp/8_Platform_Specific/Tegra/simpleGLES_EGLOutput/README.md) |

### `samples/cpp/9_CUDA_Tile/`

CUDA Tile kernels and programming patterns.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `helloTile/` | This CUDA Tile C++ sample demonstrates basic usage of tile kernels. | [README](samples/cpp/9_CUDA_Tile/helloTile/README.md) |
| `tileBmm/` | This sample demonstrates a static-persistent batched matrix multiplication (BMM) using CUDA Tile C++. | [README](samples/cpp/9_CUDA_Tile/tileBmm/README.md) |
| `tileLayerNorm/` | This sample demonstrates a persistent layer-norm forward pass using CUDA Tile C++: y = (x - mean) rsqrt(var + eps) weight + bias. | [README](samples/cpp/9_CUDA_Tile/tileLayerNorm/README.md) |
| `tileMatmul/` | This CUDA Tile C++ demo compares a masked baseline matrix-multiplication kernel with an optimized FP16-input, FP32-accumulation kernel... | [README](samples/cpp/9_CUDA_Tile/tileMatmul/README.md) |
| `tileMatmulAutotuner/` | The autotuner explores CUDA Tile matrix-multiplication tile sizes and load/store latency hints. | [README](samples/cpp/9_CUDA_Tile/tileMatmulAutotuner/README.md) |
| `tileRope/` | This sample implements a Rotary Position Embedding forward pass with CUDA Tile C++ using the split-half convention. | [README](samples/cpp/9_CUDA_Tile/tileRope/README.md) |
| `tileSpMV/` | This sample demonstrates sparse matrix-vector multiplication (SpMV) y = A x using CUDA Tile C++. | [README](samples/cpp/9_CUDA_Tile/tileSpMV/README.md) |
| `tileTranspose/` | This sample transposes an 800-by-400 float matrix using CUDA Tile C++. | [README](samples/cpp/9_CUDA_Tile/tileTranspose/README.md) |
| `tileVectorAdd/` | This sample demonstrates half-precision vector addition using CUDA Tile C++. | [README](samples/cpp/9_CUDA_Tile/tileVectorAdd/README.md) |

### `samples/cpp/10_Safety/`

CUDA Safety Toolkit examples for safety-oriented platforms.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `sharedCtx/` | This sample demonstrates sharing GPU scheduling resources between two processes, each with its own CUDA primary context. | [README](samples/cpp/10_Safety/sharedCtx/README.md) |

### `samples/python/1_GettingStarted/`

Introductory CUDA Python examples for devices, kernels, arrays, and profiling.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `blurImageUnifiedMemory/` | Blur images on GPU using modern cuda.core APIs for kernel compilation, execution, and memory management. | [README](samples/python/1_GettingStarted/blurImageUnifiedMemory/README.md) |
| `copyImageArraytoGPU/` | Copy image arrays between CPU and GPU memory using the modern cuda.core API with optimal performance through pinned memory and... | [README](samples/python/1_GettingStarted/copyImageArraytoGPU/README.md) |
| `deviceQuery/` | Query and display detailed properties of all CUDA-capable devices in your system using the modern cuda.core API. | [README](samples/python/1_GettingStarted/deviceQuery/README.md) |
| `kernelNsysProfile/` | This sample demonstrates how to profile custom CUDA C++ kernels compiled and launched with cuda.core using NVIDIA Nsight Systems. | [README](samples/python/1_GettingStarted/kernelNsysProfile/README.md) |
| `numpyVsCupy/` | This sample demonstrates performance comparison between NumPy (CPU) and CuPy (GPU) for matrix multiplication operations. | [README](samples/python/1_GettingStarted/numpyVsCupy/README.md) |
| `simplePrint/` | This sample demonstrates how to use printf() inside CUDA kernels using two different approaches: | [README](samples/python/1_GettingStarted/simplePrint/README.md) |
| `systemInfo/` | This sample demonstrates how to inspect the CUDA driver, NVML, and every installed GPU through the cuda.core.system module. | [README](samples/python/1_GettingStarted/systemInfo/README.md) |
| `vectorAdd/` | Run your first GPU kernel: add two vectors element-wise on the GPU using the cuda.core API with runtime compilation. | [README](samples/python/1_GettingStarted/vectorAdd/README.md) |

### `samples/python/2_CoreConcepts/`

CUDA Python algorithms and core execution, memory, and compilation concepts.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `binarySearch/` | This sample demonstrates the parallel binary-search algorithms exposed by cuda.compute (from the cuda-cccl package). | [README](samples/python/2_CoreConcepts/binarySearch/README.md) |
| `blockwiseSum/` | Demonstrates fundamental CUDA thread cooperation: thread/block indexing, strided loops, and block-wise reduction using shared memory. | [README](samples/python/2_CoreConcepts/blockwiseSum/README.md) |
| `cudaComputeLambdas/` | This sample demonstrates how cuda.compute (from the cuda-cccl package) accepts plain Python callables, including lambdas, as the... | [README](samples/python/2_CoreConcepts/cudaComputeLambdas/README.md) |
| `cudaGraphs/` | This sample demonstrates how to capture a multi-stage kernel pipeline as a CUDA graph with cuda.core and replay it with a single driver... | [README](samples/python/2_CoreConcepts/cudaGraphs/README.md) |
| `fftSignalAnalysis/` | Analyze signal frequencies using Fast Fourier Transform (FFT) on the GPU. | [README](samples/python/2_CoreConcepts/fftSignalAnalysis/README.md) |
| `greenContext/` | This sample demonstrates how to use green contexts with cuda.core to statically partition a GPU's streaming multiprocessors (SMs) so... | [README](samples/python/2_CoreConcepts/greenContext/README.md) |
| `jitLtoLinking/` | This sample demonstrates how to build a kernel out of two independently compiled translation units and link them at runtime with... | [README](samples/python/2_CoreConcepts/jitLtoLinking/README.md) |
| `launchConfigTuning/` | Benchmark different CUDA kernel launch configurations to find the optimal block-size setting using cuda.core APIs. | [README](samples/python/2_CoreConcepts/launchConfigTuning/README.md) |
| `matrixMulSharedMem/` | Uses nvmath.linalg.advanced.Matmul for high-performance GEMM via cuBLASLt - Compares with custom CUDA kernel using tiling and shared... | [README](samples/python/2_CoreConcepts/matrixMulSharedMem/README.md) |
| `memoryResources/` | This sample demonstrates the cuda.core memory management model: a MemoryResource owns a pool of memory and hands out Buffer objects that... | [README](samples/python/2_CoreConcepts/memoryResources/README.md) |
| `pageRank/` | Demonstrates GPU-accelerated PageRank computation for graph analysis using RAPIDS cuGraph, with cuda.core for device, stream, and GPU... | [README](samples/python/2_CoreConcepts/pageRank/README.md) |
| `parallelHistogram/` | Compute histograms on the GPU using atomic operations to handle concurrent updates from multiple threads. | [README](samples/python/2_CoreConcepts/parallelHistogram/README.md) |
| `parallelReduction/` | Efficiently sum a large array on GPU using parallel reduction. | [README](samples/python/2_CoreConcepts/parallelReduction/README.md) |
| `persistentProgramCache/` | This sample demonstrates how to persist and reuse compiled CUDA artifacts with cuda.core. | [README](samples/python/2_CoreConcepts/persistentProgramCache/README.md) |
| `prefixSum/` | Inclusive scan: output[i] = [initvalue] + input[0] + input[1] + ... + input[i] - Exclusive scan: output[i] = initvalue + input[0] +... | [README](samples/python/2_CoreConcepts/prefixSum/README.md) |
| `processCheckpoint/` | This sample demonstrates how to use the CUDA process checkpoint API via cuda.core.checkpoint.Process to suspend, capture, and restore... | [README](samples/python/2_CoreConcepts/processCheckpoint/README.md) |
| `reduction/` | Two-stage parallel reduction: each GPU block sums its chunk in shared memory (tree reduction, two elements per thread), writes one... | [README](samples/python/2_CoreConcepts/reduction/README.md) |
| `reductionMultiBlockCG/` | Single-kernel, two-stage reduction using Cooperative Groups and grid.sync() so all blocks synchronize inside one launch—no second kernel... | [README](samples/python/2_CoreConcepts/reductionMultiBlockCG/README.md) |
| `simpleZeroCopy/` | This sample demonstrates zero-copy access using cuda.core to compile and launch a kernel, and cuda.bindings.runtime for mapped pinned... | [README](samples/python/2_CoreConcepts/simpleZeroCopy/README.md) |
| `streamingCopyComputeOverlap/` | Demonstrate how to overlap memory transfers (H2D/D2H) with kernel computation using CUDA streams. | [README](samples/python/2_CoreConcepts/streamingCopyComputeOverlap/README.md) |
| `tmaTensorMap/` | This sample demonstrates how to use Tensor Memory Accelerator (TMA) descriptors with cuda.core on Hopper and later GPUs (compute... | [README](samples/python/2_CoreConcepts/tmaTensorMap/README.md) |

### `samples/python/3_FrameworkInterop/`

Custom CUDA operations integrated with PyTorch and TensorFlow.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `customPyTorchKernel/` | This sample demonstrates how to add a custom GPU operation to PyTorch using the cuda.core API. | [README](samples/python/3_FrameworkInterop/customPyTorchKernel/README.md) |
| `customTensorFlowKernel/` | Learn how to add a custom GPU operation to TensorFlow using cuda.core with tf.pyfunction. | [README](samples/python/3_FrameworkInterop/customTensorFlowKernel/README.md) |

### `samples/python/4_DistributedComputing/`

CUDA IPC, peer-to-peer, and multi-GPU distributed examples.

| Case | What it demonstrates | README |
| --- | --- | --- |
| `ipcMemoryPool/` | This sample demonstrates how to share GPU memory between Python processes using CUDA Inter-Process Communication (IPC) and cuda.core's... | [README](samples/python/4_DistributedComputing/ipcMemoryPool/README.md) |
| `multiGPUGradientAverage/` | This sample demonstrates gradient averaging across multiple GPUs using MPI and cuda.core. | [README](samples/python/4_DistributedComputing/multiGPUGradientAverage/README.md) |
| `simpleP2P/` | This sample demonstrates peer-to-peer (P2P) memory access between multiple GPUs in CUDA using the cuda.core Python library. | [README](samples/python/4_DistributedComputing/simpleP2P/README.md) |

## Reference

- [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples)
- [Bazel CUDA rules](https://github.com/bazel-contrib/rules_cuda)

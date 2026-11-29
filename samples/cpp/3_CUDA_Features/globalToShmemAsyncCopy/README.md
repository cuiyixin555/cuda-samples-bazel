# globalToShmemAsyncCopy

Copies a tile from global memory into shared memory with `cuda::memcpy_async`
and a CUDA pipeline, consumes the tile on the GPU, and validates every output.
The async-copy path requires compute capability 8.0 or newer.

Build and run with `bazel run //samples/cpp/3_CUDA_Features/globalToShmemAsyncCopy:globalToShmemAsyncCopy_demo_executable`.

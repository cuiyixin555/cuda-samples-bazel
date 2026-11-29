# libcuxxMdspan

Demonstrates CCCL/libcu++ multidimensional views: a `cuda::device_mdspan` describes a device matrix, and `cuda::shared_memory_mdspan` represents a block tile used to transpose it. The output is checked against a host reference.

This target requires CCCL 3.3 or newer. The Bazel command adds the CUDA toolkit CCCL include directory (`/usr/local/cuda/include/cccl`). This focused port exercises the mdspan and shared-memory accessor APIs; it omits upstream DLPack import/export because DLPack is a separate dependency.

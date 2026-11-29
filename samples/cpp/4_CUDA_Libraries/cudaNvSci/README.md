# cudaNvSci

The upstream sample imports NvSciBuf image buffers and NvSciSync synchronization objects into CUDA, then runs image rotation and grayscale conversion on worker threads.

This portable Bazel target is an explicit stub: the current build environment does not provide the platform NvSciBuf/NvSciSync headers or libraries. It prints `SKIP` and exits with status **77**, rather than claiming the interop was exercised. Run the full upstream sample on a supported Linux/QNX platform with NVIDIA NvSci packages and a compatible CUDA device.

# jitLto

Adapted from the upstream `jitLto` SAXPY example. NVRTC compiles a kernel and a separate device function to LTO IR; nvJitLink links/optimizes the IR for the active GPU, and the resulting cubin is loaded and run through the CUDA Driver API. The result is checked against a host reference.

Requires a CUDA Toolkit with NVRTC, nvJitLink, and a working CUDA driver/device. The Bazel target links those toolkit libraries directly.

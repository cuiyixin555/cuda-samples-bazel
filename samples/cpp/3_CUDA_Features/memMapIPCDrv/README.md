# Driver virtual-memory IPC

The parent creates a device-pinned VMM allocation, maps it locally, and exports
it as a POSIX file descriptor. It starts a separate child process, transfers
the descriptor over a Unix socket, and the child imports and maps the same
allocation with the CUDA Driver API. The child fills it on the GPU; the parent
checks the shared result. This single-GPU path needs Linux, VMM, and POSIX
shareable-handle support; unavailable device capabilities produce exit 77.

Build and run with `bazel run //samples/cpp/3_CUDA_Features/memMapIPCDrv:mem_map_ipc_drv_demo_executable`.

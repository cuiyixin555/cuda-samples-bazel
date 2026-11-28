# simpleIPC

The parent allocates a buffer and an interprocess event on each selected
mutually peer-accessible GPU. A spawned process per GPU imports all handles;
in each stage the processes wait on the relevant IPC event, write their ID to
the next buffer and record the event. The parent coordinates stage barriers
over Unix sockets. Every child checks its final buffer.

This Linux implementation uses `posix_spawn` and sockets instead of the
original shared-memory barrier, limits the group to eight GPUs, and uses a
smaller uneven buffer. One GPU still exercises cross-process IPC. Exits 77 if
no suitable GPU exists or IPC memory handles are unsupported.

Requires Bazel 9+, CUDA Toolkit (`nvcc` on `PATH`) and CUDA IPC-capable GPUs.

```bash
bazel build //samples/cpp/0_Introduction/simpleIPC:simple_ipc_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleIPC/simple_ipc_demo
```

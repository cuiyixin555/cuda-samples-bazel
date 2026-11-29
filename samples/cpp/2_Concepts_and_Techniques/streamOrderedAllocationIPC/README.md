# streamOrderedAllocationIPC

This Linux-only sample creates a POSIX-shareable CUDA memory pool, allocates
device memory from it, and transfers the pool handle and pointer export data to
a spawned child over a Unix socket. The child imports the allocation, writes
the result, and the parent verifies the shared device memory. It returns exit
77 only when CUDA memory pools or POSIX handle export are unsupported.

Requires Bazel 9+, CUDA Toolkit (`nvcc` on `PATH`), Linux and a CUDA device
supporting POSIX memory-pool handles.

```bash
bazel build //samples/cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC:streamOrderedAllocationIPC_demo_executable
./bazel-bin/samples/cpp/2_Concepts_and_Techniques/streamOrderedAllocationIPC/streamOrderedAllocationIPC_demo
```

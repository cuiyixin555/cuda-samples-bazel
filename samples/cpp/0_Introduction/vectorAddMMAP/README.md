# vectorAddMMAP

The Driver API reserves contiguous virtual address ranges, creates and maps
granularity-aligned physical stripes across the accessible VMM-capable GPUs,
and grants device 0 access with `cuMemSetAccess`. A separately compiled PTX
vector-add kernel runs on those mappings and every result is verified.

Exits 77 if device 0 does not support virtual address management. The module
path is explicit and PTX replaces the original fatbin. Requires Bazel 9+,
CUDA Toolkit (`nvcc` on `PATH`), its `lib64/stubs` driver link library, and
a compatible GPU and NVIDIA driver. The runtime linker must find the real
`libcuda.so.1`; do not put the stubs directory on `LD_LIBRARY_PATH`.

```bash
bazel build //samples/cpp/0_Introduction/vectorAddMMAP:vector_add_mmap_demo_executable
dir=./bazel-bin/samples/cpp/0_Introduction/vectorAddMMAP
"$dir/vector_add_mmap_demo" "$dir/vector_add_mmap.ptx"
```

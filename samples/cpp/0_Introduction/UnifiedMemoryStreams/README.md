# UnifiedMemoryStreams

Four CPU threads consume managed-memory matrix-vector tasks. Small tasks run
on the host after host stream attachment; larger tasks attach their managed
allocations to a worker's stream and run `cublasDgemv`. Every result is checked
against a CPU calculation after the worker streams finish.

The sizes are deterministic (six 64x64 and six 128x128 tasks) rather than the
original's random 40 tasks. Each worker has separate host and GPU streams.
Exits 77 when managed memory is unsupported. Requires Bazel 9+, CUDA Toolkit
and cuBLAS (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/UnifiedMemoryStreams:unified_memory_streams_demo_executable
./bazel-bin/samples/cpp/0_Introduction/UnifiedMemoryStreams/unified_memory_streams_demo
```

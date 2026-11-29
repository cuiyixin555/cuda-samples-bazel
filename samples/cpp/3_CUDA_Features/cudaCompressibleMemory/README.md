# Compressible device memory

The sample reserves virtual address ranges with the Driver API, maps generic
compression-backed allocations, and runs a vector SAXPY kernel over them. It
then repeats the same calculation with ordinary pinned VMM allocations and
verifies both result buffers. The process reports exit status 77 only when the
selected GPU does not advertise VMM and generic compression support.

Build with `bazel build //samples/cpp/3_CUDA_Features/cudaCompressibleMemory:cuda_compressible_memory_demo_executable`
and run the resulting `cudaCompressibleMemory_demo` binary.

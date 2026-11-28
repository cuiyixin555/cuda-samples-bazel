# simpleMPI

The root rank generates inputs and scatters them to all ranks. Each rank
computes square roots on its GPU and checks every result; MPI reduces the
local sums and the root verifies the average against a CPU reference.
Local ranks select devices round-robin, allowing multiple ranks on one GPU.
This version uses 65,539 elements per rank to exercise a partial block.

Requires Bazel 9+, `nvcc`, an MPI C++ compiler wrapper (`mpicxx`), `mpirun`,
and CUDA-capable GPUs. The CUDA runtime library must be in the runtime linker
search path on each rank.

```bash
bazel build //samples/cpp/0_Introduction/simpleMPI:simple_mpi_demo_executable
mpirun -n 2 ./bazel-bin/samples/cpp/0_Introduction/simpleMPI/simple_mpi_demo
```

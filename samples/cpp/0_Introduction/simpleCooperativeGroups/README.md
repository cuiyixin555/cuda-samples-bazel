# simpleCooperativeGroups

One 64-thread block uses cooperative groups to reduce its thread ranks, then
partitions into four 16-thread tiles and reduces the ranks in each tile. The
host verifies the whole-block sum and all four tile sums.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/simpleCooperativeGroups:simple_cooperative_groups_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleCooperativeGroups/simple_cooperative_groups_demo
```

The program reports `Test PASSED` only if all results and CUDA cleanup succeed.

# simpleVoteIntrinsics

Four warps exercise `__any_sync` and `__all_sync` using all-false, mixed and
all-true inputs. A threshold pattern also tests whole-warp and half-warp masks.
The host verifies all six vote results for every thread.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU
with 32-thread warps. Other warp sizes are reported as skipped (exit code 77).

```bash
bazel build //samples/cpp/0_Introduction/simpleVoteIntrinsics:simple_vote_intrinsics_demo_executable
./bazel-bin/samples/cpp/0_Introduction/simpleVoteIntrinsics/simple_vote_intrinsics_demo
```

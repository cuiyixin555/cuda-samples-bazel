# graphConditionalNodes

Builds a CUDA graph with an IF conditional node. A preceding GPU kernel sets
the graph condition from device data; the conditional body changes that data.
Runs both branches and checks that only the selected branch took effect.

Build and run with `bazel run //samples/cpp/3_CUDA_Features/graphConditionalNodes:graphConditionalNodes_demo_executable`.

# StreamPriorities

Creates low- and high-priority CUDA streams, runs independent device copies in
both, and checks each result. Priorities influence scheduling when work
competes; the program does not assume a particular timing order.

Build and run with `bazel run //samples/cpp/3_CUDA_Features/StreamPriorities:StreamPriorities_demo_executable`.

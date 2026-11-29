# CUB DeviceFind

Demonstrates CCCL 3.3's device-wide `cub::DeviceFind::FindIf`, `LowerBound`,
and `UpperBound` algorithms. The deterministic inputs are checked against the
corresponding C++ standard-library searches. Requires CCCL 3.3 or newer, shipped
with recent CUDA toolkits; when its headers or a usable CUDA device are absent,
the executable prints a clear `SKIP` and returns 77.

Build and run with
`bazel run //samples/cpp/4_CUDA_Libraries/cubDeviceFind:cubDeviceFind_demo_executable`.

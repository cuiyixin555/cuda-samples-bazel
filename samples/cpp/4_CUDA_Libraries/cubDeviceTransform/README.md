# CUB DeviceTransform

Demonstrates CCCL 3.3's N-input/M-output `cub::DeviceTransform` operation:
three inputs to one output (including a counting iterator), and a fused
two-input/two-output sum-and-difference transform. Both deterministic outputs
are checked against CPU calculations. Requires CCCL 3.3 or newer and a usable
CUDA device; otherwise the executable prints `SKIP` and exits with 77.

Build and run with
`bazel run //samples/cpp/4_CUDA_Libraries/cubDeviceTransform:cubDeviceTransform_demo_executable`.

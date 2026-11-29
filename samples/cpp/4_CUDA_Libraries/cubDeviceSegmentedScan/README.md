# CUB DeviceSegmentedScan

Shows device-wide exclusive segmented summation and inclusive segmented
maximum using CCCL 3.3's `cub::DeviceSegmentedScan` API. Fixed input and
segment offsets make both operations deterministic; each result is compared
with a host reference. Requires CCCL 3.3 or newer and a usable CUDA device;
missing requirements produce an explicit `SKIP` and exit code 77.

Build and run with
`bazel run //samples/cpp/4_CUDA_Libraries/cubDeviceSegmentedScan:cubDeviceSegmentedScan_demo_executable`.

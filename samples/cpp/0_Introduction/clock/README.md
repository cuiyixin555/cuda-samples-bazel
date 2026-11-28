# clock

Each of 64 CUDA blocks reduces 512 values to their minimum using CUB and
measures its own elapsed cycles with `clock64()`. The host checks every
reduction and reports the average cycles per block; timings vary by device.

Requires Bazel 9+, the CUDA Toolkit (`nvcc` on `PATH`) and a CUDA-capable GPU.

```bash
bazel build //samples/cpp/0_Introduction/clock:clock_demo_executable
./bazel-bin/samples/cpp/0_Introduction/clock/clock_demo
```

The program prints `Test PASSED` and returns zero only if the calculations and
CUDA resource cleanup succeed.

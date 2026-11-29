<!--
MIT License

Copyright (c) 2026 CUI Xin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

-->

# cuDLALayerwiseStatsHybrid

Runs a DLA loadable on a CUDA stream and optionally translates its layerwise task statistics to CSV. Inputs are filled with `0x01`. The loadable must expose task-statistics tensors even when profiling is disabled.

The statistics-buffer allocation check is corrected from upstream to check the
allocated statistics buffer rather than indexing the unrelated output array.

## Build and run

Requires a Linux aarch64 Jetson/Tegra device with a supported DLA, compatible
CUDA toolkit and cuDLA development headers and runtime library (`cudla.h` and
`libcudla.so`). The rules use a native Tegra toolchain, not cross compilation.
The loadable is supplied by the user and must be compiled for the device and
compatible with this sample; no loadable or image assets are supplied upstream.

```sh
bazel build //samples/cpp/8_Platform_Specific/Tegra/cuDLALayerwiseStatsHybrid:cuDLALayerwiseStatsHybrid_demo_executable
bazel run //samples/cpp/8_Platform_Specific/Tegra/cuDLALayerwiseStatsHybrid:cuDLALayerwiseStatsHybrid_demo_executable -- <loadable> <freqMHz> <statSupport> [filenamePrefix]
```

Pass the DLA frequency in MHz and `statSupport` as `1` to request statistics or `0` to omit them. With profiling enabled, omitting the optional filename prefix prints CSV to stdout; otherwise files are written as `<prefix>1.csv`, `<prefix>2.csv`, etc. The toolkit must also supply `cudlaExternalEtbl.hpp` and support statistics translation.

Hybrid mode additionally requires `nvcc` and the CUDA runtime.

The NVCC target defaults to `CUDA_ARCH=87` (`sm_87`, Jetson Orin); the other
accepted value is `121` (`sm_121`). For example, pass
`--action_env=CUDA_ARCH=121` on both build and run commands. Choose the value
matching the actual SoC and a CUDA toolkit/cuDLA platform that supports it.

The default toolkit is `/usr/local/cuda`. For non-default installations pass
Bazel `--action_env=CUDA_HOME=/path/to/cuda`; `CUDLA_INCLUDE_DIR` and
`CUDLA_LIB_DIR` can likewise be set via `--action_env` (defaults are
`$CUDA_HOME/include` and `/usr/lib/aarch64-linux-gnu/tegra`). Standalone builds
also accept `NVSCI_INCLUDE_DIR` and `NVSCI_LIB_DIR`, defaulting to
`/usr/include` and `/usr/lib/aarch64-linux-gnu/nvidia`. The runtime loader must
be able to locate the real cuDLA/NvSci libraries, e.g. through system loader
configuration or `LD_LIBRARY_PATH` when running; toolkit stubs are not a runtime.
The rule uses local host-installed SDKs and is not hermetic.

The upstream source is retained under its complete NVIDIA BSD license; the
Bazel rule and wrapper/interface are MIT-licensed. No CUDA Samples Common helper
headers are referenced. This migration was inspected on WSL2 x86_64 with an
RTX Ada GPU, which lacks the Tegra cuDLA/NvSci development and runtime stack;
building and executing these targets there is not validated.

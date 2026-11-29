# UnifiedMemoryPerf

This compact matrix-multiplication workload compares the eight memory paths
from the upstream sample: managed memory with synchronous/asynchronous
migration hints, managed memory without hints, mapped zero-copy, and
pageable/pinned host memory with synchronous/asynchronous copies. Devices with
concurrent managed access use prefetch; other devices use stream attachment.
Every mode is checked against a CPU matrix product. The small fixed matrix
keeps runtime bounded; timings are informational, not pass/fail thresholds.

```sh
bazel run //samples/cpp/6_Performance/UnifiedMemoryPerf:unified_memory_perf_demo_executable
```

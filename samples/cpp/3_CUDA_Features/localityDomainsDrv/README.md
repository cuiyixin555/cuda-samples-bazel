# localityDomainsDrv

Demonstrates the CUDA Driver API equivalents of locality-domain discovery,
green-context SM partitioning, locality-specific virtual-memory allocations,
and querying stream/pointer placement. A detected lack of API or device support
returns **77**; operational errors and failed placement checks return failure.

```sh
bazel build --symlink_prefix=/ //samples/cpp/3_CUDA_Features/localityDomainsDrv:localityDomainsDrv_demo_executable
bazel-bin/samples/cpp/3_CUDA_Features/localityDomainsDrv/localityDomainsDrv_demo
```

Based on NVIDIA's localityDomainsDrv sample; CUDA source retains its BSD
license. CUDA 13.3 in the current environment does not declare these Driver
APIs, so this build reports an explicit toolkit-version skip.

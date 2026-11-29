# localityDomains

Demonstrates CUDA Runtime locality-domain discovery, SM resource partitioning,
green contexts/streams, locality-specific memory pools, and querying the
resulting stream and pointer placement. It validates each reported domain and
returns failure on a mismatch. Exit status **77** means the installed toolkit
or GPU/driver does not expose the required API/capability.

```sh
bazel build --symlink_prefix=/ //samples/cpp/3_CUDA_Features/localityDomains:localityDomains_demo_executable
bazel-bin/samples/cpp/3_CUDA_Features/localityDomains/localityDomains_demo
```

Based on NVIDIA's localityDomains sample; the CUDA source retains its BSD
license. This CUDA 13.3 host lacks the locality-domain API declarations, so its
runtime path correctly reports a toolkit-capability skip.

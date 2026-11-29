# libcuxxRandom

Uses CCCL/libcu++ random engines and distributions on the GPU: `cuda::pcg64` with uniform, normal, Poisson, and Bernoulli distributions, plus `cuda::std::philox4x32`. It reports empirical statistics and validates uniform sample bounds.

Requires CCCL 3.3 or newer. The Bazel command explicitly adds `/usr/local/cuda/include/cccl` for toolkit-provided libcu++ headers.

# binomialOptions

Prices European call options by rolling back a 2,048-step Cox–Ross–Rubinstein
binomial tree. One CUDA block works on each option; two shared-memory buffers
keep each rollback step race-free. The executable checks 48 deterministic
options against an independent CPU double-precision tree implementation.

```sh
bazel build //samples/cpp/5_Domain_Specific/binomialOptions:binomial_options_demo_executable
bazel run //samples/cpp/5_Domain_Specific/binomialOptions:binomial_options_demo_executable
```

The target returns 77 only if CUDA is unavailable or the device cannot provide
the shared memory required by the configured tree. This validation-focused
port keeps the original risk-neutral tree and step count while replacing the
large performance batch with a smaller CPU/GPU comparison.

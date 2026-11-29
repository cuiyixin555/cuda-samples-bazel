# BlackScholes

Evaluates European call and put prices on the GPU using the Black–Scholes
formula. The deterministic demo compares every CUDA result with a CPU
reference using the standard-library error function (independent of the
kernel's polynomial normal-CDF approximation).

Build and run:

```sh
bazel build //samples/cpp/5_Domain_Specific/BlackScholes:black_scholes_demo_executable
bazel run //samples/cpp/5_Domain_Specific/BlackScholes:black_scholes_demo_executable
```

Returns 77 only when no usable CUDA device is present. The implementation uses
the upstream sample's option-pricing formulation, with a smaller deterministic
validation set instead of the original throughput benchmark.

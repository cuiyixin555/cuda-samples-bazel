# MonteCarloMultiGPU

Prices a European call with Monte Carlo paths distributed across all visible
CUDA devices. Each device simulates a disjoint, deterministic path interval;
the host aggregates discounted payoffs and computes the 95% confidence
half-width. The demo checks the result against an independent CPU
Black–Scholes price.

```sh
bazel build //samples/cpp/5_Domain_Specific/MonteCarloMultiGPU:monte_carlo_multi_gpu_demo_executable
bazel run //samples/cpp/5_Domain_Specific/MonteCarloMultiGPU:monte_carlo_multi_gpu_demo_executable
```

The sample explicitly exits 77 when fewer than two CUDA devices are present;
this is the expected result on a single-GPU system, not a multi-GPU pass. This
validation-oriented port uses a counter-based normal stream instead of
requiring CURAND and the original threaded/streamed benchmark harness.

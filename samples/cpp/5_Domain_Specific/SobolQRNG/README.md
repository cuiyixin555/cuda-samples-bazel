# SobolQRNG

Generates a deterministic, 32-bit Sobol low-discrepancy sequence on CUDA.
Direction numbers follow the recurrence and the first eight Joe–Kuo parameter
sets used by the upstream sample. The demo compares the GPU Gray-code result
against an independent CPU recurrence for 8,192 points in each dimension.

```sh
bazel build //samples/cpp/5_Domain_Specific/SobolQRNG:sobol_qrng_demo_executable
bazel run //samples/cpp/5_Domain_Specific/SobolQRNG:sobol_qrng_demo_executable
```

The original source includes the complete 10,200-dimension Joe–Kuo parameter
table. To avoid importing that bulky table, this focused port embeds only the
first eight parameter sets and rejects dimensions beyond that supported range.
This sample returns 77 only when CUDA is genuinely unavailable.

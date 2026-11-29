# quasirandomGenerator

Generates three dimensions of the NVIDIA sample's 31-bit Niederreiter
low-discrepancy sequence and transforms it with Moro's inverse-normal
approximation. The deterministic executable checks sequence values and
transformed samples against separate CPU recurrences; the CPU normal reference
uses bisection over the standard normal CDF rather than duplicating Moro's
polynomial.

```sh
bazel build //samples/cpp/5_Domain_Specific/quasirandomGenerator:quasirandom_generator_demo_executable
bazel run //samples/cpp/5_Domain_Specific/quasirandomGenerator:quasirandom_generator_demo_executable
```

The original CPU code generates the direction-number tables from irreducible
polynomials. This focused port uses the resulting first three 31-bit direction
vectors directly; it omits the original 63-bit table-generation machinery and
million-sample throughput benchmark. Returns 77 only when CUDA is unavailable.

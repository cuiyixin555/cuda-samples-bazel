// MIT License
//
// Copyright (c) 2026 CUI Xin
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "monte_carlo_multi_gpu.h"

#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {

constexpr double kStock = 40.0;
constexpr double kStrike = 42.0;
constexpr double kYears = 1.5;
constexpr double kRate = 0.06;
constexpr double kVolatility = 0.10;

double normal_cdf(double value) {
  return 0.5 * std::erfc(-value / std::sqrt(2.0));
}

double black_scholes_call() {
  const double root_t = std::sqrt(kYears);
  const double d1 =
      (std::log(kStock / kStrike) +
       (kRate + 0.5 * kVolatility * kVolatility) * kYears) /
      (kVolatility * root_t);
  const double d2 = d1 - kVolatility * root_t;
  return kStock * normal_cdf(d1) -
         kStrike * std::exp(-kRate * kYears) * normal_cdf(d2);
}

}  // namespace

int main() {
  double estimate = 0.0;
  double confidence = 0.0;
  int devices = 0;
  const int status =
      monte_carlo_multi_gpu::calculate(&estimate, &confidence, &devices);
  if (status != 0) return status;

  const double reference = black_scholes_call();
  const double difference = std::abs(estimate - reference);
  std::cout << "Devices: " << devices << ", Monte Carlo call: " << estimate
            << ", 95% confidence half-width: " << confidence
            << ", Black-Scholes reference: " << reference << '\n';
  if (difference > 6.0 * confidence + 5.0e-4) {
    std::cerr << "Monte Carlo estimate is outside the CPU reference bound\n";
    return EXIT_FAILURE;
  }
  std::cout << "MonteCarloMultiGPU: PASS (multi-GPU path exercised)\n";
  return EXIT_SUCCESS;
}

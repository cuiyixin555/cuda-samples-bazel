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

#include "binomial_options.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

constexpr int kSteps = 2048;

double price_cpu(const binomial_options::Option& option) {
  const double dt = option.years / kSteps;
  const double up = std::exp(option.volatility * std::sqrt(dt));
  const double down = 1.0 / up;
  const double discount = std::exp(-option.rate * dt);
  const double probability =
      (std::exp(option.rate * dt) - down) / (up - down);
  std::vector<double> values(kSteps + 1);
  for (int j = 0; j <= kSteps; ++j) {
    const double terminal =
        option.stock * std::pow(up, 2 * j - kSteps) - option.strike;
    values[j] = std::max(terminal, 0.0);
  }
  for (int step = kSteps; step > 0; --step) {
    for (int j = 0; j < step; ++j) {
      values[j] =
          discount * (probability * values[j + 1] +
                      (1.0 - probability) * values[j]);
    }
  }
  return values[0];
}

}  // namespace

int main() {
  constexpr int kOptions = 48;
  std::vector<binomial_options::Option> options(kOptions);
  for (int i = 0; i < kOptions; ++i) {
    options[i] = {5.0 + (i * 17 % 251) / 10.0,
                  1.0 + (i * 29 % 997) / 10.0,
                  0.25 + (i * 13 % 97) / 10.0,
                  0.06,
                  0.10};
  }
  std::vector<double> gpu(kOptions);
  const int status =
      binomial_options::price_gpu(options.data(), kOptions, gpu.data());
  if (status != 0) return status;

  double error_sum = 0.0;
  double reference_sum = 0.0;
  double max_error = 0.0;
  for (int i = 0; i < kOptions; ++i) {
    const double cpu = price_cpu(options[i]);
    const double error = std::abs(gpu[i] - cpu);
    error_sum += error;
    reference_sum += std::abs(cpu);
    max_error = std::max(max_error, error);
  }
  const double relative_l1 = error_sum / reference_sum;
  std::cout << "Options: " << kOptions << ", steps: " << kSteps
            << ", relative L1 error: " << relative_l1
            << ", max error: " << max_error << '\n';
  if (relative_l1 > 1.0e-10 || max_error > 1.0e-9) {
    std::cerr << "Binomial-tree CPU/GPU comparison failed\n";
    return EXIT_FAILURE;
  }
  std::cout << "binomialOptions: PASS\n";
  return EXIT_SUCCESS;
}

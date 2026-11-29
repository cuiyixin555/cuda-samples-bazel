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

#include "black_scholes.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

namespace {

double normal_cdf(double x) {
  return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

void reference(float stock, float strike, float years, double risk_free,
               double volatility, float* call, float* put) {
  const double root_t = std::sqrt(years);
  const double d1 =
      (std::log(stock / strike) +
       (risk_free + 0.5 * volatility * volatility) * years) /
      (volatility * root_t);
  const double d2 = d1 - volatility * root_t;
  const double discounted_strike = strike * std::exp(-risk_free * years);
  *call = static_cast<float>(stock * normal_cdf(d1) -
                             discounted_strike * normal_cdf(d2));
  *put = static_cast<float>(discounted_strike * normal_cdf(-d2) -
                            stock * normal_cdf(-d1));
}

}  // namespace

int main() {
  constexpr int kCount = 4096;
  constexpr float kRiskFree = 0.02f;
  constexpr float kVolatility = 0.30f;
  std::mt19937 generator(5347);
  std::uniform_real_distribution<float> stock_distribution(5.0f, 30.0f);
  std::uniform_real_distribution<float> strike_distribution(1.0f, 100.0f);
  std::uniform_real_distribution<float> years_distribution(0.25f, 10.0f);
  std::vector<float> stock(kCount), strike(kCount), years(kCount);
  std::vector<float> calls(kCount), puts(kCount);

  for (int i = 0; i < kCount; ++i) {
    stock[i] = stock_distribution(generator);
    strike[i] = strike_distribution(generator);
    years[i] = years_distribution(generator);
  }

  const int status = black_scholes::calculate_gpu(
      stock.data(), strike.data(), years.data(), kCount, kRiskFree,
      kVolatility, calls.data(), puts.data());
  if (status != 0) return status;

  double error_sum = 0.0;
  double reference_sum = 0.0;
  double maximum_error = 0.0;
  for (int i = 0; i < kCount; ++i) {
    float expected_call = 0.0f;
    float expected_put = 0.0f;
    reference(stock[i], strike[i], years[i], kRiskFree, kVolatility,
              &expected_call, &expected_put);
    for (const auto& pair :
         {std::pair<float, float>{calls[i], expected_call},
          std::pair<float, float>{puts[i], expected_put}}) {
      const double error = std::abs(pair.first - pair.second);
      error_sum += error;
      reference_sum += std::abs(pair.second);
      maximum_error = std::max(maximum_error, error);
    }
  }
  const double relative_l1 = error_sum / reference_sum;
  std::cout << "Options: " << 2 * kCount << ", relative L1 error: "
            << relative_l1 << ", max error: " << maximum_error << '\n';
  if (relative_l1 > 2.0e-6 || maximum_error > 2.0e-4) {
    std::cerr << "Black-Scholes comparison failed\n";
    return EXIT_FAILURE;
  }
  std::cout << "BlackScholes: PASS\n";
  return EXIT_SUCCESS;
}

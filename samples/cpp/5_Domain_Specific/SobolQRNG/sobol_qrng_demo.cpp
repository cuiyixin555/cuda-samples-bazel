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

#include "sobol_qrng.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

struct SobolParameters {
  int degree;
  unsigned int polynomial;
  unsigned int initial[7];
};

// The first eight Joe–Kuo direction-number parameter sets used by the source
// sample; dimension zero is the canonical powers-of-two sequence.
constexpr SobolParameters kParameters[] = {
    {0, 0, {0, 0, 0, 0, 0, 0, 0}},
    {1, 0, {1, 0, 0, 0, 0, 0, 0}},
    {2, 1, {1, 3, 0, 0, 0, 0, 0}},
    {3, 1, {1, 3, 1, 0, 0, 0, 0}},
    {3, 2, {1, 1, 1, 0, 0, 0, 0}},
    {4, 1, {1, 1, 3, 3, 0, 0, 0}},
    {4, 4, {1, 3, 5, 13, 0, 0, 0}},
    {5, 2, {1, 1, 5, 5, 17, 0, 0}},
};

void make_directions(int dimensions, std::uint32_t* directions) {
  for (int dimension = 0; dimension < dimensions; ++dimension) {
    std::uint32_t* direction =
        directions + dimension * sobol_qrng::kDirectionBits;
    if (dimension == 0) {
      for (int bit = 0; bit < sobol_qrng::kDirectionBits; ++bit)
        direction[bit] = 1u << (31 - bit);
      continue;
    }

    const SobolParameters& parameters = kParameters[dimension];
    for (int bit = 0; bit < parameters.degree; ++bit)
      direction[bit] =
          parameters.initial[bit] << (31 - bit);
    for (int bit = parameters.degree; bit < sobol_qrng::kDirectionBits;
         ++bit) {
      std::uint32_t value =
          direction[bit - parameters.degree] ^
          (direction[bit - parameters.degree] >> parameters.degree);
      for (int coefficient = 1; coefficient < parameters.degree;
           ++coefficient) {
        const unsigned int bit_position =
            parameters.degree - 1 - coefficient;
        if ((parameters.polynomial >> bit_position) & 1u)
          value ^= direction[bit - coefficient];
      }
      direction[bit] = value;
    }
  }
}

void generate_cpu(int vectors, int dimensions,
                  const std::uint32_t* directions, float* output) {
  constexpr float kScale = 1.0f / 4294967296.0f;
  for (int dimension = 0; dimension < dimensions; ++dimension) {
    const std::uint32_t* direction =
        directions + dimension * sobol_qrng::kDirectionBits;
    std::uint32_t value = 0;
    output[dimension * vectors] = 0.0f;
    for (int index = 1; index < vectors; ++index) {
      unsigned int bit = 0;
      unsigned int n = static_cast<unsigned int>(index);
      while ((n & 1u) == 0u) {
        ++bit;
        n >>= 1;
      }
      value ^= direction[bit];
      output[dimension * vectors + index] = value * kScale;
    }
  }
}

}  // namespace

int main() {
  constexpr int kVectors = 8192;
  constexpr int kDimensions = 8;
  std::vector<std::uint32_t> directions(
      kDimensions * sobol_qrng::kDirectionBits);
  std::vector<float> gpu(kVectors * kDimensions);
  std::vector<float> cpu(kVectors * kDimensions);
  make_directions(kDimensions, directions.data());

  const int status = sobol_qrng::generate_gpu(
      kVectors, kDimensions, directions.data(), gpu.data());
  if (status != 0) return status;
  generate_cpu(kVectors, kDimensions, directions.data(), cpu.data());

  double error_sum = 0.0;
  double reference_sum = 0.0;
  float max_error = 0.0f;
  for (std::size_t i = 0; i < gpu.size(); ++i) {
    const float error = std::abs(gpu[i] - cpu[i]);
    error_sum += error;
    reference_sum += std::abs(cpu[i]);
    max_error = std::max(max_error, error);
  }
  const double relative_l1 = error_sum / reference_sum;
  std::cout << "Sobol sequence: " << kVectors << " vectors x " << kDimensions
            << " dimensions, relative L1 error: " << relative_l1
            << ", max error: " << max_error << '\n';
  if (relative_l1 > 1.0e-7 || max_error > 1.0e-7f) {
    std::cerr << "Sobol CPU/GPU comparison failed\n";
    return EXIT_FAILURE;
  }
  std::cout << "SobolQRNG: PASS\n";
  return EXIT_SUCCESS;
}

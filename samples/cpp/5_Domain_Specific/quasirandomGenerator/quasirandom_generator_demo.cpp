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

#include "quasirandom_generator.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

constexpr std::uint32_t kDirections[quasi_random::kDimensions]
                                   [quasi_random::kResolution] = {
    {0x40000000, 0x20000000, 0x10000000, 0x08000000, 0x04000000,
     0x02000000, 0x01000000, 0x00800000, 0x00400000, 0x00200000,
     0x00100000, 0x00080000, 0x00040000, 0x00020000, 0x00010000,
     0x00008000, 0x00004000, 0x00002000, 0x00001000, 0x00000800,
     0x00000400, 0x00000200, 0x00000100, 0x00000080, 0x00000040,
     0x00000020, 0x00000010, 0x00000008, 0x00000004, 0x00000002,
     0x00000001},
    {0x40000000, 0x60000000, 0x50000000, 0x78000000, 0x44000000,
     0x66000000, 0x55000000, 0x7f800000, 0x40400000, 0x60600000,
     0x50500000, 0x78780000, 0x44440000, 0x66660000, 0x55550000,
     0x7fff8000, 0x40004000, 0x60006000, 0x50005000, 0x78007800,
     0x44004400, 0x66006600, 0x55005500, 0x7f807f80, 0x40404040,
     0x60606060, 0x50505050, 0x78787878, 0x44444444, 0x66666666,
     0x55555555},
    {0x60000000, 0x48000000, 0x38000000, 0x7a000000, 0x5e000000,
     0x36800000, 0x65800000, 0x4b200000, 0x3e600000, 0x7ec80000,
     0x5db80000, 0x315a0000, 0x603e0000, 0x487e8000, 0x385d8000,
     0x7a312000, 0x5e606000, 0x36c84800, 0x65b83800, 0x4b5a7a00,
     0x3e3e5e00, 0x7efeb680, 0x5ddde580, 0x31116b20, 0x60005e60,
     0x480036c8, 0x380065b8, 0x7a004b5a, 0x5e003e3e, 0x36807efe,
     0x65805ddd}};

double normal_cdf(double value) {
  return 0.5 * std::erfc(-value / std::sqrt(2.0));
}

double positive_normal_quantile(double probability) {
  double lower = 0.0;
  double upper = 10.0;
  for (int i = 0; i < 80; ++i) {
    const double middle = 0.5 * (lower + upper);
    if (normal_cdf(middle) < probability)
      lower = middle;
    else
      upper = middle;
  }
  return 0.5 * (lower + upper);
}

void make_cpu_reference(int count, float* uniforms, float* normal_samples) {
  constexpr double kScale = 1.0 / 2147483649.0;
  constexpr double kUnsignedScale = 1.0 / 4294967295.0;
  for (int dimension = 0; dimension < quasi_random::kDimensions;
       ++dimension) {
    std::uint32_t value = 0;
    for (int index = 0; index < count; ++index) {
      value = 0;
      for (int bit = 0; bit < quasi_random::kResolution; ++bit)
        if ((static_cast<unsigned int>(index) >> bit) & 1u)
          value ^= kDirections[dimension][bit];
      const std::size_t offset =
          static_cast<std::size_t>(dimension) * count + index;
      uniforms[offset] = static_cast<float>((value + 1.0) * kScale);

      const std::uint32_t x = value << 1;
      const bool positive = x >= 0x80000000u;
      const std::uint32_t folded =
          positive ? 0xffffffffu - x : x;
      const double tail_probability =
          (static_cast<double>(folded) + 0.5) * kUnsignedScale;
      const double probability = 1.0 - tail_probability;
      const double magnitude = positive_normal_quantile(probability);
      normal_samples[offset] =
          static_cast<float>(positive ? magnitude : -magnitude);
    }
  }
}

}  // namespace

int main() {
  constexpr int kCount = 4096;
  constexpr std::size_t kTotal =
      static_cast<std::size_t>(kCount) * quasi_random::kDimensions;
  std::vector<std::uint32_t> directions(kTotal / kCount *
                                        quasi_random::kResolution);
  for (int dimension = 0; dimension < quasi_random::kDimensions; ++dimension)
    for (int bit = 0; bit < quasi_random::kResolution; ++bit)
      directions[dimension * quasi_random::kResolution + bit] =
          kDirections[dimension][bit];
  std::vector<float> gpu_uniforms(kTotal), gpu_normals(kTotal);
  std::vector<float> cpu_uniforms(kTotal), cpu_normals(kTotal);
  const int status = quasi_random::generate_gpu(
      kCount, directions.data(), gpu_uniforms.data(), gpu_normals.data());
  if (status != 0) return status;
  make_cpu_reference(kCount, cpu_uniforms.data(), cpu_normals.data());

  double uniform_error = 0.0;
  double normal_error = 0.0;
  double normal_reference = 0.0;
  double max_uniform_error = 0.0;
  double max_normal_error = 0.0;
  for (std::size_t i = 0; i < kTotal; ++i) {
    const double ue = std::abs(gpu_uniforms[i] - cpu_uniforms[i]);
    const double ne = std::abs(gpu_normals[i] - cpu_normals[i]);
    uniform_error += ue;
    normal_error += ne;
    normal_reference += std::abs(cpu_normals[i]);
    max_uniform_error = std::max(max_uniform_error, ue);
    max_normal_error = std::max(max_normal_error, ne);
  }
  const double uniform_l1 = uniform_error / kTotal;
  const double normal_l1 = normal_error / normal_reference;
  std::cout << "Niederreiter: " << kCount << " samples x "
            << quasi_random::kDimensions
            << " dimensions, uniform max error: " << max_uniform_error
            << ", normal relative L1 error: " << normal_l1
            << ", normal max error: " << max_normal_error << '\n';
  if (uniform_l1 > 1.0e-7 || max_uniform_error > 1.0e-7 ||
      normal_l1 > 2.0e-5 || max_normal_error > 2.0e-4) {
    std::cerr << "Niederreiter CPU/GPU comparison failed\n";
    return EXIT_FAILURE;
  }
  std::cout << "quasirandomGenerator: PASS\n";
  return EXIT_SUCCESS;
}

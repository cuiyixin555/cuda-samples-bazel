/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "monte_carlo_multi_gpu.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kPathCount = 131072;
constexpr unsigned int kSeed = 1234;
constexpr double kStock = 40.0;
constexpr double kStrike = 42.0;
constexpr double kYears = 1.5;
constexpr double kRate = 0.06;
constexpr double kVolatility = 0.10;
constexpr double kPi = 3.14159265358979323846;

__device__ unsigned int mix_bits(unsigned int value) {
  value ^= value >> 16;
  value *= 0x7feb352du;
  value ^= value >> 15;
  value *= 0x846ca68bu;
  value ^= value >> 16;
  return value;
}

__global__ void simulate_paths(unsigned int first_path, int count,
                               double* discounted_payoffs) {
  const unsigned int local = blockIdx.x * blockDim.x + threadIdx.x;
  if (local >= static_cast<unsigned int>(count)) return;
  const unsigned int path = first_path + local;
  const unsigned int random_a = mix_bits(kSeed + 2u * path);
  const unsigned int random_b = mix_bits(kSeed + 2u * path + 1u);
  const double u1 = (static_cast<double>(random_a) + 0.5) / 4294967296.0;
  const double u2 = (static_cast<double>(random_b) + 0.5) / 4294967296.0;
  const double normal = sqrt(-2.0 * log(u1)) * cos(2.0 * kPi * u2);
  const double drift =
      (kRate - 0.5 * kVolatility * kVolatility) * kYears;
  const double diffusion = kVolatility * sqrt(kYears) * normal;
  const double terminal = kStock * exp(drift + diffusion);
  const double payoff = terminal > kStrike ? terminal - kStrike : 0.0;
  discounted_payoffs[local] = exp(-kRate * kYears) * payoff;
}

bool check(cudaError_t result, const char* operation) {
  if (result == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
  return false;
}

}  // namespace

int monte_carlo_multi_gpu::calculate(double* estimate,
                                     double* confidence_95,
                                     int* devices_used) {
  int device_count = 0;
  cudaError_t error = cudaGetDeviceCount(&device_count);
  if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver ||
      (error == cudaSuccess && device_count == 0)) {
    std::fprintf(stderr, "SKIP: CUDA device enumeration is unavailable\n");
    return 77;
  }
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(error));
    return EXIT_FAILURE;
  }
  if (device_count < 2) {
    std::fprintf(stderr,
                 "SKIP: MonteCarloMultiGPU requires at least two CUDA devices; "
                 "found %d\n",
                 device_count);
    return 77;
  }

  std::vector<double> payoffs(kPathCount);
  bool ok = true;
  int first_path = 0;
  for (int device = 0; device < device_count && ok; ++device) {
    const int count =
        kPathCount / device_count + (device < kPathCount % device_count);
    if (count == 0) continue;
    double* d_payoffs = nullptr;
    ok = check(cudaSetDevice(device), "cudaSetDevice") &&
         check(cudaMalloc(&d_payoffs, static_cast<size_t>(count) *
                                         sizeof(double)),
               "cudaMalloc payoffs");
    if (ok) {
      simulate_paths<<<(count + 255) / 256, 256>>>(
          static_cast<unsigned int>(first_path), count, d_payoffs);
      ok = check(cudaGetLastError(), "simulate_paths launch") &&
           check(cudaDeviceSynchronize(), "simulate_paths execution") &&
           check(cudaMemcpy(payoffs.data() + first_path, d_payoffs,
                            static_cast<size_t>(count) * sizeof(double),
                            cudaMemcpyDeviceToHost),
                 "copy payoffs");
    }
    if (d_payoffs != nullptr) {
      const cudaError_t free_error = cudaFree(d_payoffs);
      if (ok && !check(free_error, "cudaFree payoffs")) ok = false;
    }
    first_path += count;
  }
  if (!ok) return EXIT_FAILURE;

  double sum = 0.0;
  double sum_squares = 0.0;
  for (double payoff : payoffs) {
    sum += payoff;
    sum_squares += payoff * payoff;
  }
  *estimate = sum / kPathCount;
  const double sample_variance =
      (sum_squares - sum * sum / kPathCount) / (kPathCount - 1);
  *confidence_95 = 1.96 * std::sqrt(sample_variance / kPathCount);
  *devices_used = device_count;
  return 0;
}

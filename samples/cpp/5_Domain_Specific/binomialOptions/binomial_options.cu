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

#include "binomial_options.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kSteps = 2048;
constexpr int kThreads = 128;

__global__ void binomial_kernel(const binomial_options::Option* options,
                                double* output, int steps) {
  __shared__ double current[kSteps + 1];
  __shared__ double next[kSteps + 1];
  const int tid = threadIdx.x;
  const binomial_options::Option option = options[blockIdx.x];
  const double dt = option.years / steps;
  const double up = exp(option.volatility * sqrt(dt));
  const double down = 1.0 / up;
  const double discount = exp(-option.rate * dt);
  const double probability =
      (exp(option.rate * dt) - down) / (up - down);

  for (int j = tid; j <= steps; j += blockDim.x) {
    const double terminal =
        option.stock * exp((2.0 * j - steps) * log(up)) - option.strike;
    current[j] = terminal > 0.0 ? terminal : 0.0;
  }
  __syncthreads();

  for (int step = steps; step > 0; --step) {
    for (int j = tid; j < step; j += blockDim.x) {
      next[j] = discount *
                (probability * current[j + 1] +
                 (1.0 - probability) * current[j]);
    }
    __syncthreads();
    for (int j = tid; j < step; j += blockDim.x) current[j] = next[j];
    __syncthreads();
  }
  if (tid == 0) output[blockIdx.x] = current[0];
}

}  // namespace

int binomial_options::price_gpu(const Option* options, int count,
                                double* calls) {
  int device_count = 0;
  cudaError_t error = cudaGetDeviceCount(&device_count);
  if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver ||
      (error == cudaSuccess && device_count == 0)) {
    std::fprintf(stderr, "SKIP: no usable CUDA device\n");
    return 77;
  }
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(error));
    return EXIT_FAILURE;
  }
  cudaDeviceProp properties{};
  error = cudaGetDeviceProperties(&properties, 0);
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceProperties: %s\n",
                 cudaGetErrorString(error));
    return EXIT_FAILURE;
  }
  if (properties.sharedMemPerBlock < 2 * (kSteps + 1) * sizeof(double)) {
    std::fprintf(stderr, "SKIP: device lacks shared memory for this tree size\n");
    return 77;
  }

  Option* d_options = nullptr;
  double* d_calls = nullptr;
  const size_t option_bytes = count * sizeof(Option);
  const size_t result_bytes = count * sizeof(double);
  auto check = [](cudaError_t result, const char* operation) {
    if (result == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
    return false;
  };
  bool ok = check(cudaMalloc(&d_options, option_bytes), "cudaMalloc options") &&
            check(cudaMalloc(&d_calls, result_bytes), "cudaMalloc results") &&
            check(cudaMemcpy(d_options, options, option_bytes,
                            cudaMemcpyHostToDevice),
                  "copy options");
  if (ok) {
    binomial_kernel<<<count, kThreads>>>(d_options, d_calls, kSteps);
    ok = check(cudaGetLastError(), "binomial_kernel launch") &&
         check(cudaDeviceSynchronize(), "binomial_kernel execution") &&
         check(cudaMemcpy(calls, d_calls, result_bytes,
                          cudaMemcpyDeviceToHost),
               "copy results");
  }
  cudaFree(d_calls);
  cudaFree(d_options);
  return ok ? 0 : EXIT_FAILURE;
}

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

#include "black_scholes.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace {

__device__ float approximate_cdf(float x) {
  const float a1 = 0.31938153f;
  const float a2 = -0.356563782f;
  const float a3 = 1.781477937f;
  const float a4 = -1.821255978f;
  const float a5 = 1.330274429f;
  const float k = 1.0f / (1.0f + 0.2316419f * fabsf(x));
  float tail = 0.3989422804014327f * expf(-0.5f * x * x) *
               (k * (a1 + k * (a2 + k * (a3 + k * (a4 + k * a5)))));
  return x > 0.0f ? 1.0f - tail : tail;
}

__global__ void black_scholes_kernel(const float* stock, const float* strike,
                                     const float* years, float risk_free,
                                     float volatility, int count,
                                     float* calls, float* puts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float root_t = sqrtf(years[i]);
  const float d1 = (logf(stock[i] / strike[i]) +
                    (risk_free + 0.5f * volatility * volatility) * years[i]) /
                   (volatility * root_t);
  const float d2 = d1 - volatility * root_t;
  const float discount = expf(-risk_free * years[i]);
  calls[i] = stock[i] * approximate_cdf(d1) -
             strike[i] * discount * approximate_cdf(d2);
  puts[i] = strike[i] * discount * approximate_cdf(-d2) -
            stock[i] * approximate_cdf(-d1);
}

}  // namespace

int black_scholes::calculate_gpu(const float* stock, const float* strike,
                                 const float* years, int count,
                                 float risk_free, float volatility,
                                 float* calls, float* puts) {
  int device_count = 0;
  cudaError_t error = cudaGetDeviceCount(&device_count);
  if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver ||
      (error == cudaSuccess && device_count == 0)) {
    std::cerr << "SKIP: no usable CUDA device\n";
    return 77;
  }
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(error));
    return EXIT_FAILURE;
  }

  float *d_stock = nullptr, *d_strike = nullptr, *d_years = nullptr;
  float *d_calls = nullptr, *d_puts = nullptr;
  const size_t bytes = static_cast<size_t>(count) * sizeof(float);
  auto check = [](cudaError_t result, const char* operation) {
    if (result == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
    return false;
  };
  bool ok = check(cudaMalloc(&d_stock, bytes), "cudaMalloc stock") &&
            check(cudaMalloc(&d_strike, bytes), "cudaMalloc strike") &&
            check(cudaMalloc(&d_years, bytes), "cudaMalloc years") &&
            check(cudaMalloc(&d_calls, bytes), "cudaMalloc calls") &&
            check(cudaMalloc(&d_puts, bytes), "cudaMalloc puts") &&
            check(cudaMemcpy(d_stock, stock, bytes, cudaMemcpyHostToDevice),
                  "copy stock") &&
            check(cudaMemcpy(d_strike, strike, bytes, cudaMemcpyHostToDevice),
                  "copy strike") &&
            check(cudaMemcpy(d_years, years, bytes, cudaMemcpyHostToDevice),
                  "copy years");
  if (ok) {
    black_scholes_kernel<<<(count + 127) / 128, 128>>>(
        d_stock, d_strike, d_years, risk_free, volatility, count, d_calls,
        d_puts);
    ok = check(cudaGetLastError(), "black_scholes_kernel launch") &&
         check(cudaDeviceSynchronize(), "black_scholes_kernel execution") &&
         check(cudaMemcpy(calls, d_calls, bytes, cudaMemcpyDeviceToHost),
               "copy calls") &&
         check(cudaMemcpy(puts, d_puts, bytes, cudaMemcpyDeviceToHost),
               "copy puts");
  }
  cudaFree(d_puts);
  cudaFree(d_calls);
  cudaFree(d_years);
  cudaFree(d_strike);
  cudaFree(d_stock);
  return ok ? 0 : EXIT_FAILURE;
}

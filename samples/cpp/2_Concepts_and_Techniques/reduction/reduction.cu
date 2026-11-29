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
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "reduction.h"

#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <vector>

namespace {
__device__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset /= 2)
    value += __shfl_down_sync(0xffffffff, value, offset);
  return value;
}

__global__ void reduce_kernel(const float* input, float* output, int n) {
  __shared__ float shared[256];
  int tid = threadIdx.x;
  int i = blockIdx.x * (blockDim.x * 2) + tid;
  float sum = (i < n ? input[i] : 0.0f);
  if (i + blockDim.x < n) sum += input[i + blockDim.x];
  sum = warp_sum(sum);
  if ((tid & 31) == 0) shared[tid >> 5] = sum;
  __syncthreads();
  if (tid < 8) {
    sum = shared[tid];
  } else {
    sum = 0.0f;
  }
  if (tid < 8) sum = warp_sum(sum);
  if (tid == 0) output[blockIdx.x] = sum;
}
}  // namespace

namespace reduction_demo {
bool run_demo() {
  constexpr int n = 1 << 20;
  constexpr int threads = 256;
  constexpr int blocks = (n + (threads * 2) - 1) / (threads * 2);
  std::vector<float> host(n);
  for (int i = 0; i < n; ++i) host[i] = 1.0f;
  float* input = nullptr;
  float* output = nullptr;
  if (cudaMalloc(&input, n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&output, blocks * sizeof(float)) != cudaSuccess) {
    std::cerr << "CUDA allocation failed\n";
    return false;
  }
  cudaMemcpy(input, host.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  reduce_kernel<<<blocks, threads>>>(input, output, n);
  std::vector<float> partial(blocks);
  cudaMemcpy(partial.data(), output, blocks * sizeof(float), cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
  float gpu = 0.0f;
  for (float value : partial) gpu += value;
  cudaFree(output);
  cudaFree(input);
  const bool passed = std::fabs(gpu - static_cast<float>(n)) < 0.01f;
  std::cout << "Reduction sum: " << gpu << " (expected " << n << ")\n";
  return passed;
}
}  // namespace reduction_demo

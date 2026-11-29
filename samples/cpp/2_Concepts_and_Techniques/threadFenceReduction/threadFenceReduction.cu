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

#include "threadFenceReduction.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

namespace {
__device__ unsigned int retirement_count = 0;

__global__ void thread_fence_reduce(const float* input, float* partial,
                                    float* output, unsigned int n) {
  extern __shared__ float shared[];
  unsigned int tid = threadIdx.x;
  unsigned int i = blockIdx.x * (blockDim.x * 2) + tid;
  unsigned int grid_size = blockDim.x * 2 * gridDim.x;
  float sum = 0.0f;
  while (i < n) {
    sum += input[i];
    if (i + blockDim.x < n) sum += input[i + blockDim.x];
    i += grid_size;
  }
  shared[tid] = sum;
  __syncthreads();
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) shared[tid] += shared[tid + s];
    __syncthreads();
  }
  if (tid == 0) partial[blockIdx.x] = shared[0];
  __threadfence();
  __shared__ bool am_last;
  if (tid == 0) {
    unsigned int ticket = atomicInc(&retirement_count, gridDim.x);
    am_last = ticket == gridDim.x - 1;
  }
  __syncthreads();
  if (am_last) {
    float last_sum = 0.0f;
    for (unsigned int i = tid; i < gridDim.x; i += blockDim.x)
      last_sum += partial[i];
    shared[tid] = last_sum;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
      if (tid < s) shared[tid] += shared[tid + s];
      __syncthreads();
    }
    if (tid == 0) {
      output[0] = shared[0];
      retirement_count = 0;
    }
  }
}
}  // namespace

namespace thread_fence_reduction_demo {
bool run_demo() {
  constexpr unsigned int n = 1 << 20;
  constexpr unsigned int threads = 256;
  constexpr unsigned int blocks = 64;
  unsigned int zero = 0;
  cudaMemcpyToSymbol(retirement_count, &zero, sizeof(unsigned int));
  std::vector<float> host(n, 1.0f);
  float *input = nullptr, *partial = nullptr, *output = nullptr;
  if (cudaMalloc(&input, n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&partial, blocks * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&output, sizeof(float)) != cudaSuccess) return false;
  cudaMemcpy(input, host.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  thread_fence_reduce<<<blocks, threads, threads * sizeof(float)>>>(
      input, partial, output, n);
  float gpu = 0.0f;
  cudaMemcpy(&gpu, output, sizeof(float), cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
  bool passed = gpu == static_cast<float>(n);
  std::cout << "Thread-fence reduction sum: " << gpu
            << " (expected " << n << ")\n";
  cudaFree(output);
  cudaFree(partial);
  cudaFree(input);
  return passed;
}
}  // namespace thread_fence_reduction_demo

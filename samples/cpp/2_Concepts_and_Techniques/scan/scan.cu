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

#include "scan.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

namespace {
__global__ void block_scan(unsigned int* input, unsigned int* output,
                           unsigned int* block_sums, unsigned int n) {
  __shared__ unsigned int temp[512];
  unsigned int tid = threadIdx.x;
  unsigned int gid = blockIdx.x * blockDim.x + tid;
  temp[tid] = gid < n ? input[gid] : 0;
  __syncthreads();
  for (unsigned int offset = 1; offset < blockDim.x; offset <<= 1) {
    unsigned int value = 0;
    if (tid >= offset) value = temp[tid - offset];
    __syncthreads();
    if (tid >= offset) temp[tid] += value;
    __syncthreads();
  }
  if (gid < n) output[gid] = tid == 0 ? 0 : temp[tid - 1];
  if (tid == blockDim.x - 1) block_sums[blockIdx.x] = temp[tid];
}

__global__ void add_offsets(unsigned int* output, const unsigned int* block_sums,
                            unsigned int n) {
  unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < n && blockIdx.x > 0) output[gid] += block_sums[blockIdx.x - 1];
}

}  // namespace

namespace scan_demo {
bool run_demo() {
  constexpr unsigned int n = 1 << 16;
  constexpr unsigned int threads = 256;
  unsigned int blocks = (n + threads - 1) / threads;
  std::vector<unsigned int> host(n);
  for (unsigned int i = 0; i < n; ++i) host[i] = i % 7;
  unsigned int *input = nullptr, *output = nullptr, *sums = nullptr;
  if (cudaMalloc(&input, n * sizeof(unsigned int)) != cudaSuccess ||
      cudaMalloc(&output, n * sizeof(unsigned int)) != cudaSuccess ||
      cudaMalloc(&sums, blocks * sizeof(unsigned int)) != cudaSuccess) return false;
  cudaMemcpy(input, host.data(), n * sizeof(unsigned int), cudaMemcpyHostToDevice);
  block_scan<<<blocks, threads>>>(input, output, sums, n);
  std::vector<unsigned int> block_values(blocks);
  cudaMemcpy(block_values.data(), sums, blocks * sizeof(unsigned int), cudaMemcpyDeviceToHost);
  unsigned int running = 0;
  for (unsigned int i = 0; i < blocks; ++i) {
    running += block_values[i];
    block_values[i] = running;
  }
  cudaMemcpy(sums, block_values.data(), blocks * sizeof(unsigned int), cudaMemcpyHostToDevice);
  add_offsets<<<blocks, threads>>>(output, sums, n);
  cudaDeviceSynchronize();
  std::vector<unsigned int> gpu(n);
  cudaMemcpy(gpu.data(), output, n * sizeof(unsigned int), cudaMemcpyDeviceToHost);
  bool passed = true;
  unsigned int expected = 0;
  for (unsigned int i = 0; i < n; ++i) {
    if (gpu[i] != expected) {
      std::cout << "Mismatch at " << i << ": GPU " << gpu[i]
                << ", expected " << expected << "\n";
      passed = false;
      break;
    }
    expected += host[i];
  }
  std::cout << "Exclusive scan elements: " << n << "\n";
  cudaFree(sums);
  cudaFree(output);
  cudaFree(input);
  return passed;
}
}  // namespace scan_demo

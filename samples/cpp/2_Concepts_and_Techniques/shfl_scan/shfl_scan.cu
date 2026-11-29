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

#include "shfl_scan.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

namespace {
__global__ void shfl_exclusive_scan(int* data, int* block_sums, unsigned int n) {
  __shared__ int warp_totals[8];
  unsigned int tid = threadIdx.x;
  unsigned int gid = blockIdx.x * blockDim.x + tid;
  unsigned int lane = tid & 31;
  unsigned int warp = tid >> 5;
  int value = gid < n ? data[gid] : 0;
  int inclusive = value;
  for (int offset = 1; offset < 32; offset <<= 1) {
    int other = __shfl_up_sync(0xffffffff, inclusive, offset);
    if (lane >= offset) inclusive += other;
  }
  if (lane == 31) warp_totals[warp] = inclusive;
  __syncthreads();
  if (warp == 0) {
    int value2 = lane < (blockDim.x >> 5) ? warp_totals[lane] : 0;
    int inclusive2 = value2;
    for (int offset = 1; offset < 8; offset <<= 1) {
      int other = __shfl_up_sync(0xff, inclusive2, offset);
      if (lane >= offset) inclusive2 += other;
    }
    if (lane < 8) warp_totals[lane] = inclusive2;
  }
  __syncthreads();
  int block_offset = warp == 0 ? 0 : warp_totals[warp - 1];
  if (gid < n) data[gid] = block_offset + inclusive - value;
  if (tid == blockDim.x - 1 && block_sums) block_sums[blockIdx.x] = block_offset + inclusive;
}

__global__ void add_block_offsets(int* data, const int* offsets, unsigned int n) {
  unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < n && blockIdx.x > 0) data[gid] += offsets[blockIdx.x - 1];
}
}  // namespace

namespace shfl_scan_demo {
bool run_demo() {
  constexpr unsigned int n = 65536;
  constexpr unsigned int threads = 256;
  unsigned int blocks = n / threads;
  std::vector<int> host(n);
  for (unsigned int i = 0; i < n; ++i) host[i] = static_cast<int>(i % 5 + 1);
  int* data = nullptr;
  int* block_sums = nullptr;
  if (cudaMalloc(&data, n * sizeof(int)) != cudaSuccess ||
      cudaMalloc(&block_sums, blocks * sizeof(int)) != cudaSuccess) return false;
  cudaMemcpy(data, host.data(), n * sizeof(int), cudaMemcpyHostToDevice);
  shfl_exclusive_scan<<<blocks, threads>>>(data, block_sums, n);
  std::vector<int> sums(blocks);
  cudaMemcpy(sums.data(), block_sums, blocks * sizeof(int), cudaMemcpyDeviceToHost);
  int running = 0;
  for (unsigned int i = 0; i < blocks; ++i) {
    running += sums[i];
    sums[i] = running;
  }
  cudaMemcpy(block_sums, sums.data(), blocks * sizeof(int), cudaMemcpyHostToDevice);
  add_block_offsets<<<blocks, threads>>>(data, block_sums, n);
  cudaDeviceSynchronize();
  std::vector<int> gpu(n);
  cudaMemcpy(gpu.data(), data, n * sizeof(int), cudaMemcpyDeviceToHost);
  bool passed = true;
  int expected = 0;
  for (unsigned int i = 0; i < n; ++i) {
    if (gpu[i] != expected) {
      std::cout << "Mismatch at " << i << ": GPU " << gpu[i]
                << ", expected " << expected << "\n";
      passed = false;
      break;
    }
    expected += host[i];
  }
  std::cout << "Shuffle exclusive scan elements: " << n << "\n";
  cudaFree(block_sums);
  cudaFree(data);
  return passed;
}
}  // namespace shfl_scan_demo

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

#include "reductionMultiBlockCG.h"

#include <cuda_runtime.h>
#include <cooperative_groups.h>

#include <cmath>
#include <iostream>
#include <vector>

namespace cg = cooperative_groups;

namespace {
__global__ void mbcg_reduce(const float* input, float* output, unsigned int n) {
  cg::thread_block block = cg::this_thread_block();
  cg::grid_group grid = cg::this_grid();
  extern __shared__ float sums[];
  float value = 0.0f;
  for (unsigned int i = grid.thread_rank(); i < n; i += grid.size())
    value += input[i];
  sums[block.thread_rank()] = value;
  cg::sync(block);
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (block.thread_rank() < s) sums[block.thread_rank()] += sums[block.thread_rank() + s];
    cg::sync(block);
  }
  if (block.thread_rank() == 0) output[blockIdx.x] = sums[0];
  cg::sync(grid);
  if (grid.thread_rank() == 0) {
    float total = 0.0f;
    for (unsigned int i = 0; i < gridDim.x; ++i) total += output[i];
    output[0] = total;
  }
}
}  // namespace

namespace reduction_multi_block_cg_demo {
int run_demo() {
  cudaDeviceProp prop{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
    std::cerr << "CUDA device query failed\n";
    return 1;
  }
  if (!prop.cooperativeLaunch) {
    std::cout << "GPU does not support cooperative kernel launch (SM 6.0+ required)\n";
    return 77;
  }
  constexpr int n = 1 << 20;
  constexpr int threads = 256;
  int blocks = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, mbcg_reduce, threads,
                                                    threads * sizeof(float)) != cudaSuccess)
    return 1;
  int multiprocessors = prop.multiProcessorCount;
  blocks = blocks * multiprocessors;
  if (blocks > prop.maxGridSize[0]) blocks = prop.maxGridSize[0];
  if (blocks < 1) return 1;
  std::vector<float> host(n, 1.0f);
  float* input = nullptr;
  float* output = nullptr;
  if (cudaMalloc(&input, n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&output, blocks * sizeof(float)) != cudaSuccess)
    return 1;
  cudaMemcpy(input, host.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  dim3 grid(blocks);
  dim3 block(threads);
  // n has the wrong type in args if const_cast is used here; copy unsigned value.
  unsigned int length = n;
  void* launch_args[] = {&input, &output, &length};
  cudaError_t err = cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(mbcg_reduce), grid, block, launch_args,
      threads * sizeof(float), nullptr);
  if (err != cudaSuccess) {
    std::cerr << "Cooperative launch failed: " << cudaGetErrorString(err) << "\n";
    cudaFree(input);
    cudaFree(output);
    return 77;
  }
  float gpu = 0.0f;
  err = cudaMemcpy(&gpu, output, sizeof(float), cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
  cudaFree(output);
  cudaFree(input);
  const bool passed = err == cudaSuccess && std::fabs(gpu - n) < 0.01f;
  std::cout << "Multi-block sum: " << gpu << " (expected " << n << ")\n";
  return passed ? 0 : 1;
}
}  // namespace reduction_multi_block_cg_demo

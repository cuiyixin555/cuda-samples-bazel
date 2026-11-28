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

#include "simple_aw_barrier.h"

#include <cooperative_groups.h>
#include <cuda/barrier>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>

namespace cg = cooperative_groups;

namespace {

constexpr int kThreads = 128;
constexpr int kElements = 1048579;

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

class DeviceMemory {
 public:
  ~DeviceMemory() { release(); }

  bool release() {
    bool ok = true;
    if (partials != nullptr) {
      ok = check_cuda(cudaFree(partials), "cudaFree(partials)") && ok;
      partials = nullptr;
    }
    if (b != nullptr) {
      ok = check_cuda(cudaFree(b), "cudaFree(b)") && ok;
      b = nullptr;
    }
    if (a != nullptr) {
      ok = check_cuda(cudaFree(a), "cudaFree(a)") && ok;
      a = nullptr;
    }
    return ok;
  }

  float* a = nullptr;
  float* b = nullptr;
  double* partials = nullptr;
};

__device__ double block_sum(double value, double* warp_sums,
                            cuda::barrier<cuda::thread_scope_block>& barrier,
                            cg::thread_block_tile<32> tile) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value += tile.shfl_down(value, offset);
  }
  if (tile.thread_rank() == 0) {
    warp_sums[tile.meta_group_rank()] = value;
  }
  auto token = barrier.arrive();
  barrier.wait(std::move(token));
  if (tile.meta_group_rank() == 0) {
    value = tile.thread_rank() < kThreads / 32
                ? warp_sums[tile.thread_rank()] : 0.0;
    for (int offset = 16; offset > 0; offset /= 2) {
      value += tile.shfl_down(value, offset);
    }
  }
  return value;
}

__global__ void normalize(float* a, float* b, double* partials, int size) {
  const cg::thread_block block = cg::this_thread_block();
  const cg::grid_group grid = cg::this_grid();
  const auto tile = cg::tiled_partition<32>(block);
  __shared__ double warp_sums[kThreads / 32];
  __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
  if (block.thread_rank() == 0) {
    init(&barrier, kThreads);
  }
  block.sync();

  double sum = 0.0;
  for (int i = grid.thread_rank(); i < size; i += grid.size()) {
    sum += static_cast<double>(a[i]) * b[i];
  }
  sum = block_sum(sum, warp_sums, barrier, tile);
  if (block.thread_rank() == 0) {
    partials[blockIdx.x] = sum;
  }
  grid.sync();

  if (blockIdx.x == 0) {
    sum = 0.0;
    for (int i = block.thread_rank(); i < gridDim.x; i += block.size()) {
      sum += partials[i];
    }
    sum = block_sum(sum, warp_sums, barrier, tile);
    if (block.thread_rank() == 0) {
      partials[0] = sqrt(sum);
    }
  }
  grid.sync();
  const double norm = partials[0];
  for (int i = grid.thread_rank(); i < size; i += grid.size()) {
    a[i] = static_cast<float>(a[i] / norm);
    b[i] = static_cast<float>(b[i] / norm);
  }
}

}  // namespace

namespace simple_aw_barrier {

int run_demo() {
  int device = 0;
  cudaDeviceProp properties{};
  if (!check_cuda(cudaGetDevice(&device), "cudaGetDevice") ||
      !check_cuda(cudaGetDeviceProperties(&properties, device),
                  "cudaGetDeviceProperties")) {
    return EXIT_FAILURE;
  }
  if (properties.major < 7 || !properties.cooperativeLaunch) {
    std::cout << "SKIPPED: requires SM 7.0 and cooperative launch support\n";
    return 77;
  }
  int blocks_per_sm = 0;
  if (!check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                      &blocks_per_sm, normalize, kThreads, 0),
                  "cudaOccupancyMaxActiveBlocksPerMultiprocessor")) {
    return EXIT_FAILURE;
  }
  int blocks = std::min(blocks_per_sm * properties.multiProcessorCount,
                        (kElements + kThreads - 1) / kThreads);
  if (blocks <= 0) {
    std::cerr << "No resident blocks available for cooperative launch\n";
    return EXIT_FAILURE;
  }

  std::vector<float> a(kElements);
  std::vector<float> b(kElements);
  double dot = 0.0;
  for (int i = 0; i < kElements; ++i) {
    a[i] = static_cast<float>(1 + i % 2);
    b[i] = static_cast<float>(1 + i % 3);
    dot += static_cast<double>(a[i]) * b[i];
  }
  const double norm = std::sqrt(dot);
  DeviceMemory memory;
  constexpr std::size_t bytes = kElements * sizeof(float);
  if (!check_cuda(cudaMalloc(&memory.a, bytes), "cudaMalloc(a)") ||
      !check_cuda(cudaMalloc(&memory.b, bytes), "cudaMalloc(b)") ||
      !check_cuda(cudaMalloc(&memory.partials, blocks * sizeof(double)),
                  "cudaMalloc(partials)") ||
      !check_cuda(cudaMemcpy(memory.a, a.data(), bytes, cudaMemcpyHostToDevice),
                  "cudaMemcpy(a)") ||
      !check_cuda(cudaMemcpy(memory.b, b.data(), bytes, cudaMemcpyHostToDevice),
                  "cudaMemcpy(b)")) {
    return EXIT_FAILURE;
  }
  int size = kElements;
  void* args[] = {&memory.a, &memory.b, &memory.partials, &size};
  if (!check_cuda(cudaLaunchCooperativeKernel(
                      reinterpret_cast<void*>(normalize), blocks, kThreads,
                      args), "cudaLaunchCooperativeKernel") ||
      !check_cuda(cudaMemcpy(a.data(), memory.a, bytes, cudaMemcpyDeviceToHost),
                  "cudaMemcpy(a result)") ||
      !check_cuda(cudaMemcpy(b.data(), memory.b, bytes, cudaMemcpyDeviceToHost),
                  "cudaMemcpy(b result)")) {
    return EXIT_FAILURE;
  }
  bool ok = true;
  for (int i = 0; i < kElements; ++i) {
    const float expected_a = static_cast<float>((1 + i % 2) / norm);
    const float expected_b = static_cast<float>((1 + i % 3) / norm);
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
        std::fabs(a[i] - expected_a) > 1e-7f ||
        std::fabs(b[i] - expected_b) > 1e-7f) {
      std::cerr << "Mismatch at " << i << ": " << a[i] << ", " << b[i]
                << "; expected " << expected_a << ", " << expected_b << '\n';
      ok = false;
      break;
    }
  }
  ok = memory.release() && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_aw_barrier

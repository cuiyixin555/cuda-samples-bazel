/* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#include "clock.h"

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include <array>
#include <iostream>

namespace {

constexpr int kThreads = 256;
constexpr int kBlocks = 64;

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

struct Minimum {
  __device__ float operator()(float a, float b) const { return fminf(a, b); }
};

__global__ void timed_minimum(const float* input, float* output,
                              unsigned long long* elapsed) {
  using Reduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ unsigned long long start;
  if (threadIdx.x == 0) {
    start = clock64();
  }
  __syncthreads();
  float values[2] = {input[threadIdx.x], input[threadIdx.x + kThreads]};
  const float minimum = Reduce(storage).Reduce(values, Minimum{});
  __syncthreads();
  if (threadIdx.x == 0) {
    output[blockIdx.x] = minimum;
    elapsed[blockIdx.x] = clock64() - start;
  }
}

class DeviceMemory {
 public:
  ~DeviceMemory() { release(); }

  bool release() {
    bool ok = true;
    if (elapsed != nullptr) {
      ok = check_cuda(cudaFree(elapsed), "cudaFree(elapsed)") && ok;
      elapsed = nullptr;
    }
    if (output != nullptr) {
      ok = check_cuda(cudaFree(output), "cudaFree(output)") && ok;
      output = nullptr;
    }
    if (input != nullptr) {
      ok = check_cuda(cudaFree(input), "cudaFree(input)") && ok;
      input = nullptr;
    }
    return ok;
  }

  float* input = nullptr;
  float* output = nullptr;
  unsigned long long* elapsed = nullptr;
};

}  // namespace

namespace clock_demo {

bool run_demo() {
  std::array<float, kThreads * 2> input{};
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((i + 17) % input.size());
  }
  std::array<float, kBlocks> output{};
  std::array<unsigned long long, kBlocks> elapsed{};
  DeviceMemory memory;
  if (!check_cuda(cudaMalloc(&memory.input, sizeof(input)), "cudaMalloc(input)") ||
      !check_cuda(cudaMalloc(&memory.output, sizeof(output)), "cudaMalloc(output)") ||
      !check_cuda(cudaMalloc(&memory.elapsed, sizeof(elapsed)),
                  "cudaMalloc(elapsed)") ||
      !check_cuda(cudaMemcpy(memory.input, input.data(), sizeof(input),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy(input)")) {
    return false;
  }

  timed_minimum<<<kBlocks, kThreads>>>(memory.input, memory.output,
                                       memory.elapsed);
  if (!check_cuda(cudaGetLastError(), "timed_minimum") ||
      !check_cuda(cudaMemcpy(output.data(), memory.output, sizeof(output),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy(output)") ||
      !check_cuda(cudaMemcpy(elapsed.data(), memory.elapsed, sizeof(elapsed),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy(elapsed)")) {
    return false;
  }

  long double total = 0;
  bool correct = true;
  for (int i = 0; i < kBlocks; ++i) {
    if (output[i] != 0.0f || elapsed[i] == 0) {
      std::cerr << "Invalid result for block " << i << ": minimum "
                << output[i] << ", cycles " << elapsed[i] << '\n';
      correct = false;
      break;
    }
    total += elapsed[i];
  }
  if (correct) {
    std::cout << "Average clocks/block = " << total / kBlocks << '\n';
  }
  return memory.release() && correct;
}

}  // namespace clock_demo

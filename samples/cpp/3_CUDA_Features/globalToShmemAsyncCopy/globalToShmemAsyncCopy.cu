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

#include "globalToShmemAsyncCopy.h"

#include <cuda/pipeline>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

namespace {

bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  return false;
}

__global__ void async_copy_and_scale(float* output, const float* input) {
  __shared__ float tile[256];
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  cuda::pipeline<cuda::thread_scope_thread> pipeline = cuda::make_pipeline();
  pipeline.producer_acquire();
  cuda::memcpy_async(&tile[threadIdx.x], &input[index], sizeof(float), pipeline);
  pipeline.producer_commit();
  pipeline.consumer_wait();
  __syncthreads();
  output[index] = tile[threadIdx.x] * 2.0f + 1.0f;
  pipeline.consumer_release();
}

}  // namespace

int global_to_shmem_async_copy::run_demo() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    cudaGetLastError();
    return 77;
  }
  int device = 0;
  cudaDeviceProp properties{};
  if (!check(cudaGetDevice(&device), "cudaGetDevice") ||
      !check(cudaGetDeviceProperties(&properties, device),
             "cudaGetDeviceProperties")) {
    return 1;
  }
  if (properties.major < 8) {
    std::fprintf(stderr, "Async global-to-shared copy requires SM 8.0 or newer.\n");
    return 77;
  }

  constexpr int kCount = 4096;
  std::vector<float> input(kCount);
  std::vector<float> output(kCount, 0.0f);
  for (int i = 0; i < kCount; ++i) input[i] = static_cast<float>(i) * 0.25f;

  float* device_input = nullptr;
  float* device_output = nullptr;
  bool passed = false;
  if (!check(cudaMalloc(&device_input, kCount * sizeof(float)), "cudaMalloc(input)") ||
      !check(cudaMalloc(&device_output, kCount * sizeof(float)),
             "cudaMalloc(output)") ||
      !check(cudaMemcpy(device_input, input.data(), kCount * sizeof(float),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy(input)")) {
    goto cleanup;
  }

  async_copy_and_scale<<<kCount / 256, 256>>>(device_output, device_input);
  if (!check(cudaGetLastError(), "async_copy_and_scale") ||
      !check(cudaDeviceSynchronize(), "cudaDeviceSynchronize") ||
      !check(cudaMemcpy(output.data(), device_output, kCount * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy(output)")) {
    goto cleanup;
  }
  passed = true;
  for (int i = 0; i < kCount; ++i) {
    const float expected = input[i] * 2.0f + 1.0f;
    if (output[i] != expected) {
      std::fprintf(stderr, "Mismatch at %d: got %.7g expected %.7g\n", i,
                   output[i], expected);
      passed = false;
      break;
    }
  }
  std::printf("Asynchronously copied and consumed %d values through shared memory.\n",
              kCount);

cleanup:
  if (device_input) check(cudaFree(device_input), "cudaFree(input)");
  if (device_output) check(cudaFree(device_output), "cudaFree(output)");
  return passed ? 0 : 1;
}

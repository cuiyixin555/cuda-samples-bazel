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

#include "StreamPriorities.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

namespace {

bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  return false;
}

__global__ void copy_values(int* output, const int* input, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) output[index] = input[index];
}

}  // namespace

int stream_priorities::run_demo() {
  int device_count = 0;
  const cudaError_t device_status = cudaGetDeviceCount(&device_count);
  if (device_status != cudaSuccess || device_count == 0) {
    cudaGetLastError();
    return 77;
  }

  constexpr int kCount = 1 << 20;
  std::vector<int> input(kCount);
  std::vector<int> low_result(kCount, -1);
  std::vector<int> high_result(kCount, -1);
  for (int i = 0; i < kCount; ++i) input[i] = i * 3 + 7;

  int* device_input = nullptr;
  int* device_low = nullptr;
  int* device_high = nullptr;
  cudaStream_t low_stream = nullptr;
  cudaStream_t high_stream = nullptr;
  cudaEvent_t low_done = nullptr;
  cudaEvent_t high_done = nullptr;
  bool passed = false;
  int low_priority = 0;
  int high_priority = 0;

  if (!check(cudaDeviceGetStreamPriorityRange(&low_priority, &high_priority),
             "cudaDeviceGetStreamPriorityRange") ||
      !check(cudaMalloc(&device_input, kCount * sizeof(int)), "cudaMalloc(input)") ||
      !check(cudaMalloc(&device_low, kCount * sizeof(int)), "cudaMalloc(low)") ||
      !check(cudaMalloc(&device_high, kCount * sizeof(int)), "cudaMalloc(high)") ||
      !check(cudaMemcpy(device_input, input.data(), kCount * sizeof(int),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy(input)") ||
      !check(cudaStreamCreateWithPriority(&low_stream, cudaStreamNonBlocking,
                                          low_priority),
             "cudaStreamCreateWithPriority(low)") ||
      !check(cudaStreamCreateWithPriority(&high_stream, cudaStreamNonBlocking,
                                          high_priority),
             "cudaStreamCreateWithPriority(high)") ||
      !check(cudaEventCreate(&low_done), "cudaEventCreate(low)") ||
      !check(cudaEventCreate(&high_done), "cudaEventCreate(high)")) {
    goto cleanup;
  }

  copy_values<<<(kCount + 255) / 256, 256, 0, low_stream>>>(device_low, device_input,
                                                            kCount);
  if (!check(cudaGetLastError(), "copy_values(low)")) goto cleanup;
  copy_values<<<(kCount + 255) / 256, 256, 0, high_stream>>>(device_high,
                                                             device_input, kCount);
  if (!check(cudaGetLastError(), "copy_values(high)") ||
      !check(cudaEventRecord(low_done, low_stream), "cudaEventRecord(low)") ||
      !check(cudaEventRecord(high_done, high_stream), "cudaEventRecord(high)") ||
      !check(cudaEventSynchronize(low_done), "cudaEventSynchronize(low)") ||
      !check(cudaEventSynchronize(high_done), "cudaEventSynchronize(high)") ||
      !check(cudaMemcpy(low_result.data(), device_low, kCount * sizeof(int),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy(low)") ||
      !check(cudaMemcpy(high_result.data(), device_high, kCount * sizeof(int),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy(high)")) {
    goto cleanup;
  }

  passed = low_result == input && high_result == input;
  std::printf("Stream priority range: low=%d high=%d; both stream results checked.\n",
              low_priority, high_priority);

cleanup:
  if (low_done) check(cudaEventDestroy(low_done), "cudaEventDestroy(low)");
  if (high_done) check(cudaEventDestroy(high_done), "cudaEventDestroy(high)");
  if (low_stream) check(cudaStreamDestroy(low_stream), "cudaStreamDestroy(low)");
  if (high_stream) check(cudaStreamDestroy(high_stream), "cudaStreamDestroy(high)");
  if (device_input) check(cudaFree(device_input), "cudaFree(input)");
  if (device_low) check(cudaFree(device_low), "cudaFree(low)");
  if (device_high) check(cudaFree(device_high), "cudaFree(high)");
  return passed ? 0 : 1;
}

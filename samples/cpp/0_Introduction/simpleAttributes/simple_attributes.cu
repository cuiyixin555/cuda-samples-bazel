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

#include "simple_attributes.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kReads = 16;
constexpr int kLargeElements = 8192;

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

class Resources {
 public:
  ~Resources() { release(); }

  bool release() {
    bool ok = true;
    if (stream != nullptr) {
      ok = check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize") && ok;
      ok = check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy") && ok;
      stream = nullptr;
    }
    if (limit_changed) {
      ok = check_cuda(cudaCtxResetPersistingL2Cache(),
                      "cudaCtxResetPersistingL2Cache") && ok;
      ok = check_cuda(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, old_limit),
                      "cudaDeviceSetLimit(restore)") && ok;
      limit_changed = false;
    }
    if (result != nullptr) {
      ok = check_cuda(cudaFree(result), "cudaFree(result)") && ok;
      result = nullptr;
    }
    if (large != nullptr) {
      ok = check_cuda(cudaFree(large), "cudaFree(large)") && ok;
      large = nullptr;
    }
    if (small != nullptr) {
      ok = check_cuda(cudaFree(small), "cudaFree(small)") && ok;
      small = nullptr;
    }
    return ok;
  }

  int* small = nullptr;
  int* large = nullptr;
  int* result = nullptr;
  cudaStream_t stream = nullptr;
  std::size_t old_limit = 0;
  bool limit_changed = false;
};

__global__ void read_buffers(const int* small, int small_size,
                             const int* large, int* result) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  int sum = 0;
  for (int i = 0; i < kReads; ++i) {
    sum += small[(index * 7 + i) % small_size];
    sum += large[(index * 13 + i) % kLargeElements];
  }
  result[index] = sum;
}

}  // namespace

namespace simple_attributes {

int run_demo() {
  int device = 0;
  cudaDeviceProp properties{};
  if (!check_cuda(cudaGetDevice(&device), "cudaGetDevice") ||
      !check_cuda(cudaGetDeviceProperties(&properties, device),
                  "cudaGetDeviceProperties")) {
    return EXIT_FAILURE;
  }
  const std::size_t window_bytes =
      std::min({static_cast<std::size_t>(properties.persistingL2CacheMaxSize),
                static_cast<std::size_t>(properties.accessPolicyMaxWindowSize),
                static_cast<std::size_t>(4096 * sizeof(int))});
  const int small_size = static_cast<int>(window_bytes / sizeof(int));
  if (small_size == 0) {
    std::cout << "SKIPPED: persisting L2 cache window is unsupported\n";
    return 77;
  }
  std::vector<int> small(small_size);
  std::vector<int> large(kLargeElements);
  for (int i = 0; i < small_size; ++i) {
    small[i] = i % 17;
  }
  for (int i = 0; i < kLargeElements; ++i) {
    large[i] = i % 19;
  }

  Resources resources;
  if (!check_cuda(cudaDeviceGetLimit(&resources.old_limit,
                                     cudaLimitPersistingL2CacheSize),
                  "cudaDeviceGetLimit") ||
      !check_cuda(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,
                                     properties.persistingL2CacheMaxSize),
                  "cudaDeviceSetLimit")) {
    return EXIT_FAILURE;
  }
  resources.limit_changed = true;
  if (!check_cuda(cudaStreamCreate(&resources.stream), "cudaStreamCreate") ||
      !check_cuda(cudaMalloc(&resources.small, small.size() * sizeof(int)),
                  "cudaMalloc(small)") ||
      !check_cuda(cudaMalloc(&resources.large, large.size() * sizeof(int)),
                  "cudaMalloc(large)") ||
      !check_cuda(cudaMalloc(&resources.result, kThreads * sizeof(int)),
                  "cudaMalloc(result)") ||
      !check_cuda(cudaMemcpyAsync(resources.small, small.data(),
                                 small.size() * sizeof(int),
                                 cudaMemcpyHostToDevice, resources.stream),
                  "cudaMemcpyAsync(small)") ||
      !check_cuda(cudaMemcpyAsync(resources.large, large.data(),
                                 large.size() * sizeof(int),
                                 cudaMemcpyHostToDevice, resources.stream),
                  "cudaMemcpyAsync(large)")) {
    return EXIT_FAILURE;
  }
  cudaStreamAttrValue attribute{};
  attribute.accessPolicyWindow.base_ptr = resources.small;
  attribute.accessPolicyWindow.num_bytes = small.size() * sizeof(int);
  attribute.accessPolicyWindow.hitRatio = 1.0f;
  attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  attribute.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  if (!check_cuda(cudaStreamSetAttribute(resources.stream,
                                         cudaStreamAttributeAccessPolicyWindow,
                                         &attribute),
                  "cudaStreamSetAttribute") ||
      !check_cuda(cudaCtxResetPersistingL2Cache(), "cudaCtxResetPersistingL2Cache")) {
    return EXIT_FAILURE;
  }
  read_buffers<<<1, kThreads, 0, resources.stream>>>(
      resources.small, small_size, resources.large, resources.result);
  std::array<int, kThreads> output{};
  bool ok = check_cuda(cudaGetLastError(), "read_buffers") &&
            check_cuda(cudaMemcpyAsync(output.data(), resources.result,
                                      sizeof(output), cudaMemcpyDeviceToHost,
                                      resources.stream),
                       "cudaMemcpyAsync(result)") &&
            check_cuda(cudaStreamSynchronize(resources.stream),
                       "cudaStreamSynchronize");
  if (ok) {
    for (int index = 0; index < kThreads; ++index) {
      int expected = 0;
      for (int i = 0; i < kReads; ++i) {
        expected += small[(index * 7 + i) % small_size];
        expected += large[(index * 13 + i) % kLargeElements];
      }
      if (output[index] != expected) {
        std::cerr << "Mismatch at " << index << ": " << output[index]
                  << ", expected " << expected << '\n';
        ok = false;
        break;
      }
    }
  }
  ok = resources.release() && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_attributes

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

#include "simple_multi_gpu.h"

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

constexpr int kElements = 1048579;
constexpr int kBlocks = 32;
constexpr int kThreads = 256;

bool check_cuda(cudaError_t status, const char* operation, int device) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << "Device " << device << ": " << operation
            << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

__global__ void reduce(const float* input, float* partials, int count) {
  using BlockReduce = cub::BlockReduce<float, kThreads>;
  __shared__ typename BlockReduce::TempStorage storage;
  float sum = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    sum += input[i];
  }
  sum = BlockReduce(storage).Sum(sum);
  if (threadIdx.x == 0) {
    partials[blockIdx.x] = sum;
  }
}

class DevicePlan {
 public:
  DevicePlan() = default;
  DevicePlan(const DevicePlan&) = delete;
  DevicePlan& operator=(const DevicePlan&) = delete;
  ~DevicePlan() { release(); }

  bool initialize(int id, int first, int size) {
    device = id;
    count = size;
    if (!check_cuda(cudaSetDevice(device), "cudaSetDevice", device) ||
        !check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                    "cudaStreamCreate", device) ||
        !check_cuda(cudaMallocHost(&input, count * sizeof(float)),
                    "cudaMallocHost(input)", device) ||
        !check_cuda(cudaMallocHost(&host_sums, kBlocks * sizeof(float)),
                    "cudaMallocHost(sums)", device) ||
        !check_cuda(cudaMalloc(&device_input, count * sizeof(float)),
                    "cudaMalloc(input)", device) ||
        !check_cuda(cudaMalloc(&device_sums, kBlocks * sizeof(float)),
                    "cudaMalloc(sums)", device)) {
      return false;
    }
    for (int i = 0; i < count; ++i) {
      input[i] = static_cast<float>((first + i) % 3);
      expected += input[i];
    }
    return true;
  }

  bool submit() {
    if (!check_cuda(cudaSetDevice(device), "cudaSetDevice", device) ||
        !check_cuda(cudaMemcpyAsync(device_input, input, count * sizeof(float),
                                   cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(input)", device)) {
      return false;
    }
    reduce<<<kBlocks, kThreads, 0, stream>>>(device_input, device_sums, count);
    return check_cuda(cudaGetLastError(), "reduce", device) &&
           check_cuda(cudaMemcpyAsync(host_sums, device_sums,
                                      kBlocks * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync(sums)", device);
  }

  bool wait_and_validate() {
    if (!check_cuda(cudaSetDevice(device), "cudaSetDevice", device) ||
        !check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                    device)) {
      return false;
    }
    double sum = 0.0;
    for (int i = 0; i < kBlocks; ++i) {
      sum += host_sums[i];
    }
    if (sum != expected) {
      std::cerr << "Device " << device << ": got sum " << sum
                << ", expected " << expected << '\n';
      return false;
    }
    std::cout << "Device " << device << ": " << count
              << " elements, sum " << sum << '\n';
    return true;
  }

  bool release() {
    if (device < 0) {
      return true;
    }
    if (!check_cuda(cudaSetDevice(device), "cudaSetDevice", device)) {
      return false;
    }
    bool ok = true;
    if (stream != nullptr) {
      ok = check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize",
                      device) && ok;
    }
    if (device_sums != nullptr) {
      ok = check_cuda(cudaFree(device_sums), "cudaFree(sums)", device) && ok;
      device_sums = nullptr;
    }
    if (device_input != nullptr) {
      ok = check_cuda(cudaFree(device_input), "cudaFree(input)", device) && ok;
      device_input = nullptr;
    }
    if (host_sums != nullptr) {
      ok = check_cuda(cudaFreeHost(host_sums), "cudaFreeHost(sums)", device) && ok;
      host_sums = nullptr;
    }
    if (input != nullptr) {
      ok = check_cuda(cudaFreeHost(input), "cudaFreeHost(input)", device) && ok;
      input = nullptr;
    }
    if (stream != nullptr) {
      ok = check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy", device) && ok;
      stream = nullptr;
    }
    device = -1;
    return ok;
  }

 private:
  int device = -1;
  int count = 0;
  double expected = 0.0;
  float* input = nullptr;
  float* host_sums = nullptr;
  float* device_input = nullptr;
  float* device_sums = nullptr;
  cudaStream_t stream = nullptr;
};

}  // namespace

namespace simple_multi_gpu {

int run_demo(bool allow_single) {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && device_count == 0)) {
    std::cout << "SKIPPED: no CUDA devices available\n";
    return 77;
  }
  if (!check_cuda(status, "cudaGetDeviceCount", 0)) {
    return EXIT_FAILURE;
  }
  if (device_count < 2 && !allow_single) {
    std::cout << "SKIPPED: at least two GPUs are required\n";
    return 77;
  }
  if (device_count > kElements) {
    std::cerr << "Too many devices for the input size\n";
    return EXIT_FAILURE;
  }

  std::vector<DevicePlan> plans(device_count);
  int first = 0;
  for (int i = 0; i < device_count; ++i) {
    const int size = kElements / device_count + (i < kElements % device_count);
    if (!plans[i].initialize(i, first, size)) {
      return EXIT_FAILURE;
    }
    first += size;
  }

  const auto start = std::chrono::steady_clock::now();
  bool ok = true;
  for (int i = 0; i < device_count; ++i) {
    if (!plans[i].submit()) {
      ok = false;
      break;
    }
  }
  if (ok) {
    for (int i = 0; i < device_count; ++i) {
      ok = plans[i].wait_and_validate() && ok;
    }
  }
  const auto elapsed = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start);
  std::cout << "Processing time: " << elapsed.count() << " ms\n";
  for (int i = 0; i < device_count; ++i) {
    ok = plans[i].release() && ok;
  }
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_multi_gpu

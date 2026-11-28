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

#include "async_api.h"

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>

namespace {

__global__ void increment_kernel(int* data, std::size_t size, int increment) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < size) {
    data[index] += increment;
  }
}

bool check_cuda(cudaError_t error, const char* operation) {
  if (error == cudaSuccess) {
    return true;
  }

  std::cerr << operation << " failed: " << cudaGetErrorString(error) << '\n';
  return false;
}

bool verify_result(const int* data, std::size_t size, int expected) {
  for (std::size_t index = 0; index < size; ++index) {
    if (data[index] != expected) {
      std::cerr << "Error: data[" << index << "] = " << data[index]
                << ", expected = " << expected << '\n';
      return false;
    }
  }
  return true;
}

class CudaResources {
 public:
  ~CudaResources() { release(); }

  bool release() {
    bool succeeded = true;
    if (stop_created) {
      succeeded =
          check_cuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)") &&
          succeeded;
      stop_created = false;
    }
    if (start_created) {
      succeeded =
          check_cuda(cudaEventDestroy(start), "cudaEventDestroy(start)") &&
          succeeded;
      start_created = false;
    }
    if (device_data != nullptr) {
      succeeded = check_cuda(cudaFree(device_data), "cudaFree") && succeeded;
      device_data = nullptr;
    }
    if (host_data != nullptr) {
      succeeded =
          check_cuda(cudaFreeHost(host_data), "cudaFreeHost") && succeeded;
      host_data = nullptr;
    }
    return succeeded;
  }

  int* host_data = nullptr;
  int* device_data = nullptr;
  cudaEvent_t start{};
  cudaEvent_t stop{};
  bool start_created = false;
  bool stop_created = false;
};

}  // namespace

namespace async_api {

bool run_demo(std::size_t element_count) {
  if (element_count == 0 ||
      element_count > std::numeric_limits<std::size_t>::max() / sizeof(int)) {
    std::cerr << "Invalid element_count\n";
    return false;
  }

  int device = 0;
  cudaDeviceProp properties{};
  if (!check_cuda(cudaGetDevice(&device), "cudaGetDevice") ||
      !check_cuda(cudaGetDeviceProperties(&properties, device),
                  "cudaGetDeviceProperties")) {
    return false;
  }
  std::cout << "[asyncAPI] - Starting on CUDA device [" << properties.name
            << "]\n";

  const std::size_t byte_count = element_count * sizeof(int);
  constexpr int increment = 26;
  CudaResources resources;

  if (!check_cuda(cudaMallocHost(reinterpret_cast<void**>(&resources.host_data),
                                 byte_count),
                  "cudaMallocHost")) {
    return false;
  }
  std::memset(resources.host_data, 0, byte_count);

  if (!check_cuda(cudaMalloc(
                      reinterpret_cast<void**>(&resources.device_data),
                             byte_count),
                  "cudaMalloc")) {
    return false;
  }
  if (!check_cuda(cudaMemset(resources.device_data, 0xff, byte_count),
                  "cudaMemset")) {
    return false;
  }
  if (!check_cuda(cudaEventCreate(&resources.start),
                  "cudaEventCreate(start)")) {
    return false;
  }
  resources.start_created = true;
  if (!check_cuda(cudaEventCreate(&resources.stop),
                  "cudaEventCreate(stop)")) {
    return false;
  }
  resources.stop_created = true;

  if (!check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) {
    return false;
  }

  if (!check_cuda(cudaProfilerStart(), "cudaProfilerStart")) {
    return false;
  }
  const auto cpu_start = std::chrono::steady_clock::now();
  if (!check_cuda(cudaEventRecord(resources.start),
                  "cudaEventRecord(start)") ||
      !check_cuda(cudaMemcpyAsync(resources.device_data, resources.host_data,
                                  byte_count, cudaMemcpyHostToDevice),
                  "cudaMemcpyAsync(host-to-device)")) {
    check_cuda(cudaProfilerStop(), "cudaProfilerStop");
    return false;
  }

  constexpr int threads_per_block = 512;
  const std::size_t block_count =
      (element_count + threads_per_block - 1) / threads_per_block;
  if (block_count >
      static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
    std::cerr << "element_count requires too many CUDA blocks\n";
    check_cuda(cudaProfilerStop(), "cudaProfilerStop");
    return false;
  }
  increment_kernel<<<static_cast<unsigned int>(block_count),
                     threads_per_block>>>(
      resources.device_data, element_count, increment);
  if (!check_cuda(cudaGetLastError(), "increment_kernel")) {
    check_cuda(cudaProfilerStop(), "cudaProfilerStop");
    return false;
  }
  if (!check_cuda(cudaMemcpyAsync(resources.host_data, resources.device_data,
                                  byte_count, cudaMemcpyDeviceToHost),
                  "cudaMemcpyAsync(device-to-host)") ||
      !check_cuda(cudaEventRecord(resources.stop),
                  "cudaEventRecord(stop)")) {
    check_cuda(cudaProfilerStop(), "cudaProfilerStop");
    return false;
  }
  const auto cpu_stop = std::chrono::steady_clock::now();
  if (!check_cuda(cudaProfilerStop(), "cudaProfilerStop")) {
    return false;
  }

  std::uint64_t cpu_iterations = 0;
  while (true) {
    const cudaError_t event_status = cudaEventQuery(resources.stop);
    if (event_status == cudaSuccess) {
      break;
    }
    if (event_status != cudaErrorNotReady) {
      check_cuda(event_status, "cudaEventQuery(stop)");
      return false;
    }
    ++cpu_iterations;
  }

  float gpu_milliseconds = 0.0f;
  if (!check_cuda(cudaEventElapsedTime(
                      &gpu_milliseconds, resources.start, resources.stop),
                  "cudaEventElapsedTime")) {
    return false;
  }

  const double cpu_milliseconds =
      std::chrono::duration<double, std::milli>(cpu_stop - cpu_start).count();
  std::cout << "time spent executing by the GPU: " << gpu_milliseconds
            << " ms\n";
  std::cout << "time spent by CPU in CUDA calls: " << cpu_milliseconds
            << " ms\n";
  std::cout << "CPU executed " << cpu_iterations
            << " iterations while waiting for GPU to finish\n";
  const bool result_correct =
      verify_result(resources.host_data, element_count, increment);
  return resources.release() && result_correct;
}

}  // namespace async_api

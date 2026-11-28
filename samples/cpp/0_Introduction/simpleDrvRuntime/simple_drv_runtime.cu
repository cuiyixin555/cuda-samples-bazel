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

#ifdef SIMPLE_DRV_RUNTIME_KERNEL

extern "C" __global__ void VecAdd_kernel(const float* a, const float* b,
                                         float* result, int count) {
  const unsigned int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < static_cast<unsigned int>(count)) {
    result[i] = a[i] + b[i];
  }
}

#else

#include "simple_drv_runtime.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>
#include <iostream>

namespace {

bool check_driver(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) {
    return true;
  }
  const char* message = nullptr;
  if (cuGetErrorString(status, &message) != CUDA_SUCCESS || message == nullptr) {
    std::cerr << operation << " failed with CUDA error " << status << '\n';
  } else {
    std::cerr << operation << " failed: " << message << '\n';
  }
  return false;
}

bool check_runtime(cudaError_t status, const char* operation) {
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
      ok = check_runtime(cudaStreamSynchronize(stream), "cudaStreamSynchronize") && ok;
    }
    if (device_result != nullptr) {
      ok = check_runtime(cudaFree(device_result), "cudaFree(result)") && ok;
      device_result = nullptr;
    }
    if (device_b != nullptr) {
      ok = check_runtime(cudaFree(device_b), "cudaFree(b)") && ok;
      device_b = nullptr;
    }
    if (device_a != nullptr) {
      ok = check_runtime(cudaFree(device_a), "cudaFree(a)") && ok;
      device_a = nullptr;
    }
    if (host_result != nullptr) {
      ok = check_runtime(cudaFreeHost(host_result), "cudaFreeHost(result)") && ok;
      host_result = nullptr;
    }
    if (host_b != nullptr) {
      ok = check_runtime(cudaFreeHost(host_b), "cudaFreeHost(b)") && ok;
      host_b = nullptr;
    }
    if (host_a != nullptr) {
      ok = check_runtime(cudaFreeHost(host_a), "cudaFreeHost(a)") && ok;
      host_a = nullptr;
    }
    if (stream != nullptr) {
      ok = check_runtime(cudaStreamDestroy(stream), "cudaStreamDestroy") && ok;
      stream = nullptr;
    }
    if (module != nullptr) {
      ok = check_driver(cuModuleUnload(module), "cuModuleUnload") && ok;
      module = nullptr;
    }
    if (context != nullptr) {
      ok = check_driver(cuCtxDestroy(context), "cuCtxDestroy") && ok;
      context = nullptr;
    }
    return ok;
  }

  CUcontext context = nullptr;
  CUmodule module = nullptr;
  cudaStream_t stream = nullptr;
  float* host_a = nullptr;
  float* host_b = nullptr;
  float* host_result = nullptr;
  float* device_a = nullptr;
  float* device_b = nullptr;
  float* device_result = nullptr;
};

}  // namespace

namespace simple_drv_runtime {

bool run_demo(const char* module_path) {
  if (module_path == nullptr || *module_path == '\0') {
    std::cerr << "A module path is required\n";
    return false;
  }
  constexpr int count = 50000;
  constexpr int threads = 256;
  constexpr int blocks = (count + threads - 1) / threads;
  constexpr std::size_t bytes = count * sizeof(float);
  CUdevice device;
  Resources resources;
  if (!check_driver(cuInit(0), "cuInit") ||
      !check_driver(cuDeviceGet(&device, 0), "cuDeviceGet")) {
    return false;
  }
#if CUDA_VERSION >= 13000
  if (!check_driver(cuCtxCreate(&resources.context, nullptr, 0, device), "cuCtxCreate")) {
#else
  if (!check_driver(cuCtxCreate(&resources.context, 0, device), "cuCtxCreate")) {
#endif
    return false;
  }
  CUfunction kernel;
  if (!check_driver(cuModuleLoad(&resources.module, module_path), "cuModuleLoad") ||
      !check_driver(cuModuleGetFunction(&kernel, resources.module, "VecAdd_kernel"),
                    "cuModuleGetFunction") ||
      !check_runtime(cudaMallocHost(&resources.host_a, bytes), "cudaMallocHost(a)") ||
      !check_runtime(cudaMallocHost(&resources.host_b, bytes), "cudaMallocHost(b)") ||
      !check_runtime(cudaMallocHost(&resources.host_result, bytes), "cudaMallocHost(result)") ||
      !check_runtime(cudaMalloc(&resources.device_a, bytes), "cudaMalloc(a)") ||
      !check_runtime(cudaMalloc(&resources.device_b, bytes), "cudaMalloc(b)") ||
      !check_runtime(cudaMalloc(&resources.device_result, bytes), "cudaMalloc(result)") ||
      !check_runtime(cudaStreamCreateWithFlags(&resources.stream, cudaStreamNonBlocking),
                     "cudaStreamCreateWithFlags")) {
    return false;
  }
  for (int i = 0; i < count; ++i) {
    resources.host_a[i] = static_cast<float>(i % 997) / 997.0f;
    resources.host_b[i] = static_cast<float>(i % 991) / 991.0f;
  }
  if (!check_runtime(cudaMemcpyAsync(resources.device_a, resources.host_a, bytes,
                                    cudaMemcpyHostToDevice, resources.stream),
                     "cudaMemcpyAsync(a)") ||
      !check_runtime(cudaMemcpyAsync(resources.device_b, resources.host_b, bytes,
                                    cudaMemcpyHostToDevice, resources.stream),
                     "cudaMemcpyAsync(b)")) {
    return false;
  }
  int kernel_count = count;
  void* args[] = {&resources.device_a, &resources.device_b, &resources.device_result,
                  &kernel_count};
  if (!check_driver(cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0,
                                   resources.stream, args, nullptr), "cuLaunchKernel") ||
      !check_runtime(cudaMemcpyAsync(resources.host_result, resources.device_result, bytes,
                                    cudaMemcpyDeviceToHost, resources.stream),
                     "cudaMemcpyAsync(result)") ||
      !check_runtime(cudaStreamSynchronize(resources.stream), "cudaStreamSynchronize")) {
    return false;
  }
  for (int i = 0; i < count; ++i) {
    const float expected = resources.host_a[i] + resources.host_b[i];
    if (!std::isfinite(resources.host_result[i]) ||
        std::fabs(resources.host_result[i] - expected) > 1e-7f) {
      std::cerr << "Mismatch at " << i << ": " << resources.host_result[i]
                << ", expected " << expected << '\n';
      return false;
    }
  }
  return resources.release();
}

}  // namespace simple_drv_runtime

#endif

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

#ifdef VECTOR_ADD_DRV_KERNEL

extern "C" __global__ void VecAdd_kernel(const float* a, const float* b,
                                         float* result, int count) {
  const unsigned int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < static_cast<unsigned int>(count)) {
    result[i] = a[i] + b[i];
  }
}

#else

#include "vector_add_drv.h"

#include <cuda.h>

#include <cmath>
#include <iostream>
#include <new>
#include <vector>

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

class Resources {
 public:
  ~Resources() { release(); }

  bool release() {
    bool ok = true;
    if (result != 0) {
      ok = check_driver(cuMemFree(result), "cuMemFree(result)") && ok;
      result = 0;
    }
    if (b != 0) {
      ok = check_driver(cuMemFree(b), "cuMemFree(b)") && ok;
      b = 0;
    }
    if (a != 0) {
      ok = check_driver(cuMemFree(a), "cuMemFree(a)") && ok;
      a = 0;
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
  CUdeviceptr a = 0;
  CUdeviceptr b = 0;
  CUdeviceptr result = 0;
};

}  // namespace

namespace vector_add_drv {

bool run_demo(const char* module_path, int count) {
  if (module_path == nullptr || *module_path == '\0' || count <= 0) {
    std::cerr << "A module path and positive element count are required\n";
    return false;
  }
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
                    "cuModuleGetFunction")) {
    return false;
  }

  constexpr unsigned int threads = 256;
  const unsigned int blocks = 1 + (static_cast<unsigned int>(count) - 1) / threads;
  int max_blocks = 0;
  if (!check_driver(cuDeviceGetAttribute(&max_blocks, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                        device), "cuDeviceGetAttribute")) {
    return false;
  }
  if (blocks > static_cast<unsigned int>(max_blocks)) {
    std::cerr << "Element count exceeds the device's maximum grid size\n";
    return false;
  }
  const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
  if (!check_driver(cuMemAlloc(&resources.a, bytes), "cuMemAlloc(a)") ||
      !check_driver(cuMemAlloc(&resources.b, bytes), "cuMemAlloc(b)") ||
      !check_driver(cuMemAlloc(&resources.result, bytes), "cuMemAlloc(result)")) {
    return false;
  }

  try {
    std::vector<float> a(count), b(count), result(count);
    for (int i = 0; i < count; ++i) {
      a[i] = static_cast<float>(i % 997) / 997.0f;
      b[i] = static_cast<float>(i % 991) / 991.0f;
    }
    if (!check_driver(cuMemcpyHtoD(resources.a, a.data(), bytes), "cuMemcpyHtoD(a)") ||
        !check_driver(cuMemcpyHtoD(resources.b, b.data(), bytes), "cuMemcpyHtoD(b)")) {
      return false;
    }
    void* args[] = {&resources.a, &resources.b, &resources.result, &count};
    if (!check_driver(cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0,
                                     nullptr, args, nullptr), "cuLaunchKernel") ||
        !check_driver(cuMemcpyDtoH(result.data(), resources.result, bytes),
                      "cuMemcpyDtoH(result)")) {
      return false;
    }
    for (int i = 0; i < count; ++i) {
      const float expected = a[i] + b[i];
      if (!std::isfinite(result[i]) || std::fabs(result[i] - expected) > 1e-7f) {
        std::cerr << "Mismatch at " << i << ": " << result[i]
                  << ", expected " << expected << '\n';
        return false;
      }
    }
  } catch (const std::bad_alloc&) {
    std::cerr << "Host memory allocation failed\n";
    return false;
  }
  return resources.release();
}

}  // namespace vector_add_drv

#endif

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

#ifdef VECTOR_ADD_NVRTC_KERNEL
extern "C" __global__ void vectorAdd(const float* a, const float* b, float* c,
                                      int count) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < count) c[i] = a[i] + b[i];
}
#else

#include "vector_add_nvrtc.h"

#include <cuda.h>
#include <nvrtc.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <string>
#include <vector>

namespace {

bool check_driver(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return true;
  const char* message = nullptr;
  if (cuGetErrorString(status, &message) != CUDA_SUCCESS || message == nullptr) {
    std::cerr << operation << " failed with CUDA error " << status << '\n';
  } else {
    std::cerr << operation << " failed: " << message << '\n';
  }
  return false;
}

bool check_nvrtc(nvrtcResult status, const char* operation) {
  if (status == NVRTC_SUCCESS) return true;
  std::cerr << operation << " failed: " << nvrtcGetErrorString(status) << '\n';
  return false;
}

class Resources {
 public:
  ~Resources() { release(); }
  bool release() {
    bool ok = true;
    if (c != 0) { ok = check_driver(cuMemFree(c), "cuMemFree(c)") && ok; c = 0; }
    if (b != 0) { ok = check_driver(cuMemFree(b), "cuMemFree(b)") && ok; b = 0; }
    if (a != 0) { ok = check_driver(cuMemFree(a), "cuMemFree(a)") && ok; a = 0; }
    if (module != nullptr) {
      ok = check_driver(cuModuleUnload(module), "cuModuleUnload") && ok;
      module = nullptr;
    }
    if (program != nullptr) {
      ok = check_nvrtc(nvrtcDestroyProgram(&program), "nvrtcDestroyProgram") && ok;
    }
    if (context != nullptr) {
      ok = check_driver(cuCtxDestroy(context), "cuCtxDestroy") && ok;
      context = nullptr;
    }
    return ok;
  }
  CUcontext context = nullptr;
  nvrtcProgram program = nullptr;
  CUmodule module = nullptr;
  CUdeviceptr a = 0, b = 0, c = 0;
};

}  // namespace

namespace vector_add_nvrtc {

bool run_demo(const char* source_path) {
  if (source_path == nullptr || *source_path == '\0') {
    std::cerr << "A CUDA source path is required\n";
    return false;
  }
  try {
    std::ifstream file(source_path, std::ios::binary);
    if (!file) {
      std::cerr << "Cannot open CUDA source: " << source_path << '\n';
      return false;
    }
    const std::string source((std::istreambuf_iterator<char>(file)),
                             std::istreambuf_iterator<char>());
    if (file.bad() || source.empty()) {
      std::cerr << "Cannot read CUDA source: " << source_path << '\n';
      return false;
    }
    CUdevice device;
    Resources resources;
    if (!check_driver(cuInit(0), "cuInit") ||
        !check_driver(cuDeviceGet(&device, 0), "cuDeviceGet")) return false;
#if CUDA_VERSION >= 13000
    if (!check_driver(cuCtxCreate(&resources.context, nullptr, 0, device), "cuCtxCreate")) {
#else
    if (!check_driver(cuCtxCreate(&resources.context, 0, device), "cuCtxCreate")) {
#endif
      return false;
    }
    int major = 0, minor = 0;
    if (!check_driver(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                           device), "cuDeviceGetAttribute(major)") ||
        !check_driver(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                           device), "cuDeviceGetAttribute(minor)") ||
        !check_nvrtc(nvrtcCreateProgram(&resources.program, source.c_str(), source_path, 0,
                                        nullptr, nullptr), "nvrtcCreateProgram")) return false;
    const std::string arch = "--gpu-architecture=sm_" + std::to_string(major) + std::to_string(minor);
    const char* options[] = {arch.c_str(), "-DVECTOR_ADD_NVRTC_KERNEL"};
    const nvrtcResult compiled = nvrtcCompileProgram(resources.program, 2, options);
    std::size_t log_size = 0;
    if (!check_nvrtc(nvrtcGetProgramLogSize(resources.program, &log_size),
                     "nvrtcGetProgramLogSize")) return false;
    if (log_size > 1) {
      std::vector<char> log(log_size);
      if (!check_nvrtc(nvrtcGetProgramLog(resources.program, log.data()),
                       "nvrtcGetProgramLog")) return false;
      std::cerr << log.data() << '\n';
    }
    if (!check_nvrtc(compiled, "nvrtcCompileProgram")) return false;
    std::size_t cubin_size = 0;
    if (!check_nvrtc(nvrtcGetCUBINSize(resources.program, &cubin_size), "nvrtcGetCUBINSize"))
      return false;
    std::vector<char> cubin(cubin_size);
    if (!check_nvrtc(nvrtcGetCUBIN(resources.program, cubin.data()), "nvrtcGetCUBIN") ||
        !check_driver(cuModuleLoadData(&resources.module, cubin.data()), "cuModuleLoadData"))
      return false;
    CUfunction kernel;
    constexpr int count = 50000;
    constexpr std::size_t bytes = count * sizeof(float);
    std::vector<float> a(count), b(count), c(count);
    for (int i = 0; i < count; ++i) {
      a[i] = static_cast<float>(i % 997) / 997.0f;
      b[i] = static_cast<float>(i % 991) / 991.0f;
    }
    if (!check_driver(cuModuleGetFunction(&kernel, resources.module, "vectorAdd"),
                      "cuModuleGetFunction") ||
        !check_driver(cuMemAlloc(&resources.a, bytes), "cuMemAlloc(a)") ||
        !check_driver(cuMemAlloc(&resources.b, bytes), "cuMemAlloc(b)") ||
        !check_driver(cuMemAlloc(&resources.c, bytes), "cuMemAlloc(c)") ||
        !check_driver(cuMemcpyHtoD(resources.a, a.data(), bytes), "cuMemcpyHtoD(a)") ||
        !check_driver(cuMemcpyHtoD(resources.b, b.data(), bytes), "cuMemcpyHtoD(b)")) return false;
    int kernel_count = count;
    void* args[] = {&resources.a, &resources.b, &resources.c, &kernel_count};
    if (!check_driver(cuLaunchKernel(kernel, (count + 255) / 256, 1, 1, 256, 1, 1, 0,
                                     nullptr, args, nullptr), "cuLaunchKernel") ||
        !check_driver(cuCtxSynchronize(), "cuCtxSynchronize") ||
        !check_driver(cuMemcpyDtoH(c.data(), resources.c, bytes), "cuMemcpyDtoH")) return false;
    for (int i = 0; i < count; ++i) {
      if (!std::isfinite(c[i]) || std::fabs(a[i] + b[i] - c[i]) > 1e-5f) {
        std::cerr << "Mismatch at element " << i << '\n';
        return false;
      }
    }
    std::cout << "NVRTC compiled " << arch << "; verified " << count << " elements\n";
    return resources.release();
  } catch (const std::bad_alloc&) {
    std::cerr << "Host memory allocation failed\n";
    return false;
  }
}

}  // namespace vector_add_nvrtc
#endif

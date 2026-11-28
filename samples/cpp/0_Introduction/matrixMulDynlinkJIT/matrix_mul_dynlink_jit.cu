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

#ifdef MATRIX_MUL_DYNLINK_JIT_KERNEL
template <int tile>
__device__ void multiply(float* c, const float* a, const float* b, int inner, int columns) {
  __shared__ float as[tile][tile], bs[tile][tile];
  const int row = blockIdx.y * tile + threadIdx.y;
  const int col = blockIdx.x * tile + threadIdx.x;
  float sum = 0;
  for (int base = 0; base < inner; base += tile) {
    as[threadIdx.y][threadIdx.x] = a[row * inner + base + threadIdx.x];
    bs[threadIdx.y][threadIdx.x] = b[(base + threadIdx.y) * columns + col];
    __syncthreads();
    for (int k = 0; k < tile; ++k) sum += as[threadIdx.y][k] * bs[k][threadIdx.x];
    __syncthreads();
  }
  c[row * columns + col] = sum;
}
extern "C" __global__ void matrixMul_bs16(float* c, const float* a, const float* b,
                                           int inner, int columns) {
  multiply<16>(c, a, b, inner, columns);
}
extern "C" __global__ void matrixMul_bs32(float* c, const float* a, const float* b,
                                           int inner, int columns) {
  multiply<32>(c, a, b, inner, columns);
}
#else

#include "matrix_mul_dynlink_jit.h"
#include <cuda.h>
#include <dlfcn.h>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <string>
#include <vector>

namespace {

class Driver {
 public:
  ~Driver() {
    if (handle != nullptr && dlclose(handle) != 0) {
      std::cerr << "dlclose failed: " << dlerror() << '\n';
    }
  }
  bool open() {
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!handle) { std::cerr << "dlopen libcuda.so.1 failed: " << dlerror() << '\n'; return false; }
    return symbol(init, "cuInit") && symbol(device_get, "cuDeviceGet") &&
           symbol(device_attribute, "cuDeviceGetAttribute") &&
#if CUDA_VERSION >= 13000
           symbol(context_create, "cuCtxCreate_v4") &&
#else
           symbol(context_create, "cuCtxCreate_v2") &&
#endif
           symbol(context_destroy, "cuCtxDestroy_v2") &&
           symbol(module_load, "cuModuleLoadDataEx") &&
           symbol(module_get, "cuModuleGetFunction") &&
           symbol(module_unload, "cuModuleUnload") &&
           symbol(mem_alloc, "cuMemAlloc_v2") && symbol(mem_free, "cuMemFree_v2") &&
           symbol(copy_to, "cuMemcpyHtoD_v2") && symbol(copy_from, "cuMemcpyDtoH_v2") &&
           symbol(launch, "cuLaunchKernel") && symbol(error_string, "cuGetErrorString");
  }
  bool check(CUresult status, const char* operation) const {
    if (status == CUDA_SUCCESS) return true;
    const char* text = nullptr;
    if (error_string && error_string(status, &text) == CUDA_SUCCESS && text) {
      std::cerr << operation << " failed: " << text << '\n';
    } else {
      std::cerr << operation << " failed with CUDA error " << status << '\n';
    }
    return false;
  }
  decltype(&cuInit) init = nullptr;
  decltype(&cuDeviceGet) device_get = nullptr;
  decltype(&cuDeviceGetAttribute) device_attribute = nullptr;
  decltype(&cuCtxCreate) context_create = nullptr;
  decltype(&cuCtxDestroy) context_destroy = nullptr;
  decltype(&cuModuleLoadDataEx) module_load = nullptr;
  decltype(&cuModuleGetFunction) module_get = nullptr;
  decltype(&cuModuleUnload) module_unload = nullptr;
  decltype(&cuMemAlloc) mem_alloc = nullptr;
  decltype(&cuMemFree) mem_free = nullptr;
  decltype(&cuMemcpyHtoD) copy_to = nullptr;
  decltype(&cuMemcpyDtoH) copy_from = nullptr;
  decltype(&cuLaunchKernel) launch = nullptr;
  decltype(&cuGetErrorString) error_string = nullptr;
 private:
  template <typename T>
  bool symbol(T& target, const char* name) {
    dlerror();
    void* address = dlsym(handle, name);
    const char* error = dlerror();
    if (error != nullptr || address == nullptr) {
      std::cerr << "dlsym " << name << " failed: " << (error ? error : "null symbol") << '\n';
      return false;
    }
    target = reinterpret_cast<T>(address);
    return true;
  }
  void* handle = nullptr;
};

class Resources {
 public:
  explicit Resources(Driver& driver) : d(driver) {}
  ~Resources() { release(); }
  bool release() {
    bool ok = true;
    if (c) { ok = d.check(d.mem_free(c), "cuMemFree(c)") && ok; c = 0; }
    if (b) { ok = d.check(d.mem_free(b), "cuMemFree(b)") && ok; b = 0; }
    if (a) { ok = d.check(d.mem_free(a), "cuMemFree(a)") && ok; a = 0; }
    if (module) { ok = d.check(d.module_unload(module), "cuModuleUnload") && ok; module = nullptr; }
    if (context) { ok = d.check(d.context_destroy(context), "cuCtxDestroy") && ok; context = nullptr; }
    return ok;
  }
  Driver& d;
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUdeviceptr a = 0, b = 0, c = 0;
};
}  // namespace

namespace matrix_mul_dynlink_jit {
bool run_demo(const char* path) {
  if (path == nullptr || *path == '\0') { std::cerr << "PTX path is required\n"; return false; }
  try {
    std::ifstream file(path, std::ios::binary);
    if (!file) { std::cerr << "Cannot open PTX: " << path << '\n'; return false; }
    const std::string ptx((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (file.bad() || ptx.empty()) { std::cerr << "Cannot read PTX: " << path << '\n'; return false; }
    Driver d;
    if (!d.open()) return false;
    Resources r(d);
    CUdevice device;
    if (!d.check(d.init(0), "cuInit") || !d.check(d.device_get(&device, 0), "cuDeviceGet")) return false;
#if CUDA_VERSION >= 13000
    if (!d.check(d.context_create(&r.context, nullptr, 0, device), "cuCtxCreate")) return false;
#else
    if (!d.check(d.context_create(&r.context, 0, device), "cuCtxCreate")) return false;
#endif
    char info[8192] = {}, errors[8192] = {};
    CUjit_option options[] = {CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                              CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
                              CU_JIT_MAX_REGISTERS};
    void* values[] = {info, reinterpret_cast<void*>(static_cast<std::uintptr_t>(sizeof(info))),
                      errors, reinterpret_cast<void*>(static_cast<std::uintptr_t>(sizeof(errors))),
                      reinterpret_cast<void*>(static_cast<std::uintptr_t>(32))};
    const CUresult loaded = d.module_load(&r.module, ptx.c_str(), 5, options, values);
    if (*info) std::cout << "PTX JIT: " << info << '\n';
    if (*errors) std::cerr << "PTX JIT errors: " << errors << '\n';
    if (!d.check(loaded, "cuModuleLoadDataEx")) return false;
    int max_threads = 0;
    if (!d.check(d.device_attribute(&max_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                    device), "cuDeviceGetAttribute")) return false;
    const int tile = max_threads >= 1024 ? 32 : 16;
    if (max_threads < 256) { std::cerr << "Device cannot support 16x16 blocks\n"; return false; }
    CUfunction kernel;
    if (!d.check(d.module_get(&kernel, r.module, tile == 32 ? "matrixMul_bs32" : "matrixMul_bs16"),
                 "cuModuleGetFunction")) return false;
    const int rows = tile * 6, inner = tile * 4, columns = tile * 4;
    std::vector<float> a(rows * inner), b(inner * columns), c(rows * columns);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(static_cast<int>(i % 7) - 3);
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = static_cast<float>(static_cast<int>(i % 5) - 2);
    if (!d.check(d.mem_alloc(&r.a, a.size() * sizeof(float)), "cuMemAlloc(a)") ||
        !d.check(d.mem_alloc(&r.b, b.size() * sizeof(float)), "cuMemAlloc(b)") ||
        !d.check(d.mem_alloc(&r.c, c.size() * sizeof(float)), "cuMemAlloc(c)") ||
        !d.check(d.copy_to(r.a, a.data(), a.size() * sizeof(float)), "cuMemcpyHtoD(a)") ||
        !d.check(d.copy_to(r.b, b.data(), b.size() * sizeof(float)), "cuMemcpyHtoD(b)")) return false;
    int width_a = inner, width_b = columns;
    void* args[] = {&r.c, &r.a, &r.b, &width_a, &width_b};
    if (!d.check(d.launch(kernel, columns / tile, rows / tile, 1, tile, tile, 1,
                          0, nullptr, args, nullptr), "cuLaunchKernel") ||
        !d.check(d.copy_from(c.data(), r.c, c.size() * sizeof(float)), "cuMemcpyDtoH")) return false;
    for (int row = 0; row < rows; ++row) for (int col = 0; col < columns; ++col) {
      float expected = 0;
      for (int k = 0; k < inner; ++k) expected += a[row * inner + k] * b[k * columns + col];
      if (c[row * columns + col] != expected) {
        std::cerr << "Mismatch at (" << row << ", " << col << ")\n"; return false;
      }
    }
    std::cout << "Tile " << tile << ", verified " << rows << 'x' << columns << " results\n";
    return r.release();
  } catch (const std::bad_alloc&) {
    std::cerr << "Host memory allocation failed\n"; return false;
  }
}
}  // namespace matrix_mul_dynlink_jit
#endif

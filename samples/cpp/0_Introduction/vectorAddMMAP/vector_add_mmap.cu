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
#ifdef VECTOR_ADD_MMAP_KERNEL
extern "C" __global__ void VecAdd_kernel(const float* a, const float* b, float* c, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) c[i] = a[i] + b[i];
}
#else
#include "vector_add_mmap.h"
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>
#include <vector>

namespace {
bool check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return true;
  const char* message = nullptr;
  if (cuGetErrorString(status, &message) == CUDA_SUCCESS && message)
    std::cerr << operation << " failed: " << message << '\n';
  else std::cerr << operation << " failed with CUDA error " << status << '\n';
  return false;
}

class Mapping {
 public:
  ~Mapping() { release(); }
  bool create(std::size_t bytes, const std::vector<CUdevice>& devices, CUdevice active) {
    std::size_t granularity = 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    for (CUdevice device : devices) {
      prop.location.id = device;
      std::size_t current = 0;
      if (!check(cuMemGetAllocationGranularity(&current, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity")) return false;
      granularity = std::max(granularity, current);
    }
    if (granularity == 0) { std::cerr << "Invalid allocation granularity\n"; return false; }
    const std::size_t alignment = granularity * devices.size();
    size = ((bytes + alignment - 1) / alignment) * alignment;
    stripe = size / devices.size();
    if (!check(cuMemAddressReserve(&address, size, 0, 0, 0), "cuMemAddressReserve")) return false;
    for (CUdevice device : devices) {
      prop.location.id = device;
      if (!check(cuMemCreate(&handle, stripe, &prop, 0), "cuMemCreate")) return false;
      const CUresult result = cuMemMap(address + mapped * stripe, stripe, 0, handle, 0);
      if (result == CUDA_SUCCESS) ++mapped;
      if (!check(result, "cuMemMap")) return false;
      if (!check(cuMemRelease(handle), "cuMemRelease")) return false;
      handle = 0;
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = active;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return check(cuMemSetAccess(address, size, &access, 1), "cuMemSetAccess");
  }
  bool release() {
    bool ok = true;
    if (handle) { ok = check(cuMemRelease(handle), "cuMemRelease") && ok; handle = 0; }
    for (std::size_t i = 0; i < mapped; ++i)
      ok = check(cuMemUnmap(address + i * stripe, stripe), "cuMemUnmap") && ok;
    mapped = 0;
    if (address) { ok = check(cuMemAddressFree(address, size), "cuMemAddressFree") && ok; address = 0; }
    return ok;
  }
  CUdeviceptr address = 0;
 private:
  CUmemGenericAllocationHandle handle = 0;
  std::size_t size = 0, stripe = 0, mapped = 0;
};
class Resources {
 public:
  ~Resources() { release(); }
  bool release() {
    bool ok = c.release();
    ok = b.release() && ok;
    ok = a.release() && ok;
    if (module) { ok = check(cuModuleUnload(module), "cuModuleUnload") && ok; module = nullptr; }
    if (context) { ok = check(cuCtxDestroy(context), "cuCtxDestroy") && ok; context = nullptr; }
    return ok;
  }
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  Mapping a, b, c;
};
}  // namespace

namespace vector_add_mmap {
int run_demo(const char* module_path) {
  if (!module_path || !*module_path) { std::cerr << "A module path is required\n"; return EXIT_FAILURE; }
  try {
    CUdevice device;
    if (!check(cuInit(0), "cuInit") || !check(cuDeviceGet(&device, 0), "cuDeviceGet"))
      return EXIT_FAILURE;
    int supported = 0;
    if (!check(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
                                    device), "cuDeviceGetAttribute")) return EXIT_FAILURE;
    if (!supported) { std::cout << "SKIP: virtual address management is unsupported\n"; return 77; }
    std::vector<CUdevice> devices{device};
    int count_devices = 0;
    if (!check(cuDeviceGetCount(&count_devices), "cuDeviceGetCount")) return EXIT_FAILURE;
    for (int i = 1; i < count_devices; ++i) {
      CUdevice peer;
      int accessible = 0, peer_supported = 0;
      if (!check(cuDeviceGet(&peer, i), "cuDeviceGet(peer)") ||
          !check(cuDeviceCanAccessPeer(&accessible, device, peer), "cuDeviceCanAccessPeer") ||
          !check(cuDeviceGetAttribute(&peer_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
                                      peer), "cuDeviceGetAttribute(peer)")) return EXIT_FAILURE;
      if (accessible && peer_supported) devices.push_back(peer);
    }
    Resources r;
#if CUDA_VERSION >= 13000
    if (!check(cuCtxCreate(&r.context, nullptr, 0, device), "cuCtxCreate")) return EXIT_FAILURE;
#else
    if (!check(cuCtxCreate(&r.context, 0, device), "cuCtxCreate")) return EXIT_FAILURE;
#endif
    CUfunction kernel;
    if (!check(cuModuleLoad(&r.module, module_path), "cuModuleLoad") ||
        !check(cuModuleGetFunction(&kernel, r.module, "VecAdd_kernel"), "cuModuleGetFunction"))
      return EXIT_FAILURE;
    constexpr int count = 50000;
    constexpr std::size_t bytes = count * sizeof(float);
    std::vector<float> a(count), b(count), c(count);
    for (int i = 0; i < count; ++i) {
      a[i] = static_cast<float>(i % 997) / 997.0f;
      b[i] = static_cast<float>(i % 991) / 991.0f;
    }
    if (!r.a.create(bytes, devices, device) || !r.b.create(bytes, devices, device) ||
        !r.c.create(bytes, devices, device) ||
        !check(cuMemcpyHtoD(r.a.address, a.data(), bytes), "cuMemcpyHtoD(a)") ||
        !check(cuMemcpyHtoD(r.b.address, b.data(), bytes), "cuMemcpyHtoD(b)")) return EXIT_FAILURE;
    int n = count;
    void* args[] = {&r.a.address, &r.b.address, &r.c.address, &n};
    if (!check(cuLaunchKernel(kernel, (count + 255) / 256, 1, 1, 256, 1, 1, 0,
                              nullptr, args, nullptr), "cuLaunchKernel") ||
        !check(cuMemcpyDtoH(c.data(), r.c.address, bytes), "cuMemcpyDtoH")) return EXIT_FAILURE;
    for (int i = 0; i < count; ++i) {
      if (!std::isfinite(c[i]) || std::fabs(c[i] - (a[i] + b[i])) > 1e-7f) {
        std::cerr << "Mismatch at " << i << '\n'; return EXIT_FAILURE;
      }
    }
    std::cout << "Verified " << count << " elements with " << devices.size() << " backing device(s)\n";
    const bool ok = r.release();
    std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
  } catch (const std::bad_alloc&) {
    std::cerr << "Host memory allocation failed\n"; return EXIT_FAILURE;
  }
}
}  // namespace vector_add_mmap
#endif

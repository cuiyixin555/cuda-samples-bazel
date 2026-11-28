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

#ifdef MATRIX_MUL_DRV_KERNEL
#include <stddef.h>

template <int tile>
__device__ void multiply(float* c, const float* a, const float* b,
                         size_t inner, size_t columns) {
  __shared__ float as[tile][tile];
  __shared__ float bs[tile][tile];
  const size_t row = blockIdx.y * tile + threadIdx.y;
  const size_t col = blockIdx.x * tile + threadIdx.x;
  float sum = 0.0f;
  for (size_t base = 0; base < inner; base += tile) {
    as[threadIdx.y][threadIdx.x] = a[row * inner + base + threadIdx.x];
    bs[threadIdx.y][threadIdx.x] = b[(base + threadIdx.y) * columns + col];
    __syncthreads();
    for (int k = 0; k < tile; ++k) sum += as[threadIdx.y][k] * bs[k][threadIdx.x];
    __syncthreads();
  }
  c[row * columns + col] = sum;
}

extern "C" __global__ void matrixMul_bs8_64bit(float* c, const float* a,
                                                 const float* b, size_t inner,
                                                 size_t columns) {
  multiply<8>(c, a, b, inner, columns);
}
extern "C" __global__ void matrixMul_bs16_64bit(float* c, const float* a,
                                                  const float* b, size_t inner,
                                                  size_t columns) {
  multiply<16>(c, a, b, inner, columns);
}
extern "C" __global__ void matrixMul_bs32_64bit(float* c, const float* a,
                                                  const float* b, size_t inner,
                                                  size_t columns) {
  multiply<32>(c, a, b, inner, columns);
}
#else

#include "matrix_mul_drv.h"
#include <cuda.h>
#include <iostream>
#include <new>
#include <vector>

namespace {
bool check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return true;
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
    if (c) { ok = check(cuMemFree(c), "cuMemFree(c)") && ok; c = 0; }
    if (b) { ok = check(cuMemFree(b), "cuMemFree(b)") && ok; b = 0; }
    if (a) { ok = check(cuMemFree(a), "cuMemFree(a)") && ok; a = 0; }
    if (module) { ok = check(cuModuleUnload(module), "cuModuleUnload") && ok; module = nullptr; }
    if (context) { ok = check(cuCtxDestroy(context), "cuCtxDestroy") && ok; context = nullptr; }
    return ok;
  }
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUdeviceptr a = 0, b = 0, c = 0;
};
}  // namespace

namespace matrix_mul_drv {
bool run_demo(const char* module_path) {
  if (module_path == nullptr || *module_path == '\0') {
    std::cerr << "A module path is required\n"; return false;
  }
  try {
    Resources r;
    CUdevice device;
    if (!check(cuInit(0), "cuInit") || !check(cuDeviceGet(&device, 0), "cuDeviceGet")) return false;
#if CUDA_VERSION >= 13000
    if (!check(cuCtxCreate(&r.context, nullptr, 0, device), "cuCtxCreate")) return false;
#else
    if (!check(cuCtxCreate(&r.context, 0, device), "cuCtxCreate")) return false;
#endif
    if (!check(cuModuleLoad(&r.module, module_path), "cuModuleLoad")) return false;
    const char* names[] = {"matrixMul_bs32_64bit", "matrixMul_bs16_64bit",
                           "matrixMul_bs8_64bit"};
    int tile = 32;
    CUfunction kernel = nullptr;
    for (const char* name : names) {
      int min_grid = 0, max_block = 0;
      if (!check(cuModuleGetFunction(&kernel, r.module, name), "cuModuleGetFunction") ||
          !check(cuOccupancyMaxPotentialBlockSize(&min_grid, &max_block, kernel, nullptr,
                                                  2 * tile * tile * sizeof(float), 0),
                 "cuOccupancyMaxPotentialBlockSize")) return false;
      if (tile * tile <= max_block) break;
      tile /= 2;
    }
    if (tile < 8) { std::cerr << "No supported tile size\n"; return false; }
    const std::size_t rows = 6 * tile, inner = 4 * tile, columns = 4 * tile;
    std::vector<float> a(rows * inner), b(inner * columns), c(rows * columns);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(static_cast<int>(i % 7) - 3);
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = static_cast<float>(static_cast<int>(i % 5) - 2);
    if (!check(cuMemAlloc(&r.a, a.size() * sizeof(float)), "cuMemAlloc(a)") ||
        !check(cuMemAlloc(&r.b, b.size() * sizeof(float)), "cuMemAlloc(b)") ||
        !check(cuMemAlloc(&r.c, c.size() * sizeof(float)), "cuMemAlloc(c)") ||
        !check(cuMemcpyHtoD(r.a, a.data(), a.size() * sizeof(float)), "cuMemcpyHtoD(a)") ||
        !check(cuMemcpyHtoD(r.b, b.data(), b.size() * sizeof(float)), "cuMemcpyHtoD(b)")) return false;
    std::size_t width_a = inner, width_b = columns;
    void* args[] = {&r.c, &r.a, &r.b, &width_a, &width_b};
    if (!check(cuLaunchKernel(kernel, columns / tile, rows / tile, 1, tile, tile, 1,
                              0, nullptr, args, nullptr), "cuLaunchKernel") ||
        !check(cuMemcpyDtoH(c.data(), r.c, c.size() * sizeof(float)), "cuMemcpyDtoH")) return false;
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t col = 0; col < columns; ++col) {
        float expected = 0.0f;
        for (std::size_t k = 0; k < inner; ++k) expected += a[row * inner + k] * b[k * columns + col];
        if (c[row * columns + col] != expected) {
          std::cerr << "Mismatch at (" << row << ", " << col << ")\n"; return false;
        }
      }
    }
    std::cout << "Tile " << tile << ", verified " << rows << 'x' << columns << " results\n";
    return r.release();
  } catch (const std::bad_alloc&) {
    std::cerr << "Host memory allocation failed\n"; return false;
  }
}
}  // namespace matrix_mul_drv
#endif

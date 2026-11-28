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

#include "fp16_scalar_product.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

constexpr int kBlocks = 128;
constexpr int kThreads = 128;
constexpr int kPairs = kBlocks * kThreads * 16;

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

class DeviceMemory {
 public:
  ~DeviceMemory() { release(); }

  bool release() {
    bool ok = true;
    if (result != nullptr) {
      ok = check_cuda(cudaFree(result), "cudaFree(result)") && ok;
      result = nullptr;
    }
    if (b != nullptr) {
      ok = check_cuda(cudaFree(b), "cudaFree(b)") && ok;
      b = nullptr;
    }
    if (a != nullptr) {
      ok = check_cuda(cudaFree(a), "cudaFree(a)") && ok;
      a = nullptr;
    }
    return ok;
  }

  half2* a = nullptr;
  half2* b = nullptr;
  float* result = nullptr;
};

template <bool kIntrinsics>
__global__ void dot_product(const half2* a, const half2* b, float* results) {
  __shared__ half2 values[kThreads];
  half2 sum = __float2half2_rn(0.0f);
  const int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kPairs; i += stride) {
    if constexpr (kIntrinsics) {
      sum = __hfma2(a[i], b[i], sum);
    } else {
      sum = a[i] * b[i] + sum;
    }
  }
  values[threadIdx.x] = sum;
  __syncthreads();
  for (int offset = kThreads / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      if constexpr (kIntrinsics) {
        values[threadIdx.x] =
            __hadd2(values[threadIdx.x], values[threadIdx.x + offset]);
      } else {
        values[threadIdx.x] = values[threadIdx.x] + values[threadIdx.x + offset];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    results[blockIdx.x] =
        __low2float(values[0]) + __high2float(values[0]);
  }
}

bool validate(const std::array<float, kBlocks>& actual,
              const std::array<float, kBlocks>& expected, const char* name) {
  for (int i = 0; i < kBlocks; ++i) {
    if (actual[i] != expected[i]) {
      std::cerr << name << " block " << i << ": got " << actual[i]
                << ", expected " << expected[i] << '\n';
      return false;
    }
  }
  return true;
}

}  // namespace

namespace fp16_scalar_product {

int run_demo() {
  int device = 0;
  cudaDeviceProp properties{};
  if (!check_cuda(cudaGetDevice(&device), "cudaGetDevice") ||
      !check_cuda(cudaGetDeviceProperties(&properties, device),
                  "cudaGetDeviceProperties")) {
    return EXIT_FAILURE;
  }
  if (properties.major < 5 ||
      (properties.major == 5 && properties.minor < 3)) {
    std::cout << "SKIPPED: half2 arithmetic requires compute capability 5.3\n";
    return 77;
  }

  std::vector<half2> a(kPairs);
  std::vector<half2> b(kPairs);
  std::array<float, kBlocks> expected{};
  for (int i = 0; i < kPairs; ++i) {
    const float a0 = static_cast<float>(i % 2);
    const float a1 = static_cast<float>((i / 2) % 2);
    const float b0 = static_cast<float>((i / 3) % 2);
    const float b1 = static_cast<float>((i / 5) % 2);
    a[i] = __floats2half2_rn(a0, a1);
    b[i] = __floats2half2_rn(b0, b1);
    expected[(i % (kBlocks * kThreads)) / kThreads] += a0 * b0 + a1 * b1;
  }

  DeviceMemory memory;
  constexpr std::size_t input_bytes = kPairs * sizeof(half2);
  constexpr std::size_t output_bytes = kBlocks * sizeof(float);
  if (!check_cuda(cudaMalloc(&memory.a, input_bytes), "cudaMalloc(a)") ||
      !check_cuda(cudaMalloc(&memory.b, input_bytes), "cudaMalloc(b)") ||
      !check_cuda(cudaMalloc(&memory.result, output_bytes), "cudaMalloc(result)") ||
      !check_cuda(cudaMemcpy(memory.a, a.data(), input_bytes,
                             cudaMemcpyHostToDevice), "cudaMemcpy(a)") ||
      !check_cuda(cudaMemcpy(memory.b, b.data(), input_bytes,
                             cudaMemcpyHostToDevice), "cudaMemcpy(b)")) {
    return EXIT_FAILURE;
  }

  std::array<float, kBlocks> native{};
  std::array<float, kBlocks> intrinsics{};
  dot_product<false><<<kBlocks, kThreads>>>(memory.a, memory.b, memory.result);
  bool ok = check_cuda(cudaGetLastError(), "dot_product(native)") &&
            check_cuda(cudaMemcpy(native.data(), memory.result, output_bytes,
                                  cudaMemcpyDeviceToHost), "cudaMemcpy(native)");
  if (ok) {
    dot_product<true><<<kBlocks, kThreads>>>(memory.a, memory.b, memory.result);
    ok = check_cuda(cudaGetLastError(), "dot_product(intrinsics)") &&
         check_cuda(cudaMemcpy(intrinsics.data(), memory.result, output_bytes,
                               cudaMemcpyDeviceToHost), "cudaMemcpy(intrinsics)");
  }
  if (ok) {
    ok = validate(native, expected, "native") &&
         validate(intrinsics, expected, "intrinsics");
  }
  ok = memory.release() && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace fp16_scalar_product

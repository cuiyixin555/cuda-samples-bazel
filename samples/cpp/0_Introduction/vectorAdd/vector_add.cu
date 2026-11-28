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

#include "vector_add.h"

#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <limits>

namespace {

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

__global__ void add_vectors(const float* a, const float* b, float* result,
                            std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    result[i] = a[i] + b[i];
  }
}

class ManagedVectors {
 public:
  ~ManagedVectors() { release(); }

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

  float* a = nullptr;
  float* b = nullptr;
  float* result = nullptr;
};

}  // namespace

namespace vector_add {

bool run_demo(std::size_t element_count) {
  constexpr unsigned int threads = 256;
  if (element_count == 0 ||
      element_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    std::cerr << "Invalid element_count\n";
    return false;
  }
  const std::size_t blocks = 1 + (element_count - 1) / threads;
  int device = 0;
  cudaDeviceProp properties{};
  if (!check_cuda(cudaGetDevice(&device), "cudaGetDevice") ||
      !check_cuda(cudaGetDeviceProperties(&properties, device),
                  "cudaGetDeviceProperties")) {
    return false;
  }
  if (blocks > static_cast<std::size_t>(properties.maxGridSize[0])) {
    std::cerr << "element_count requires too many CUDA blocks\n";
    return false;
  }

  const std::size_t bytes = element_count * sizeof(float);
  ManagedVectors vectors;
  if (!check_cuda(cudaMallocManaged(&vectors.a, bytes), "cudaMallocManaged(a)") ||
      !check_cuda(cudaMallocManaged(&vectors.b, bytes), "cudaMallocManaged(b)") ||
      !check_cuda(cudaMallocManaged(&vectors.result, bytes),
                  "cudaMallocManaged(result)")) {
    return false;
  }
  for (std::size_t i = 0; i < element_count; ++i) {
    vectors.a[i] = static_cast<float>(i % 997) / 997.0f;
    vectors.b[i] = static_cast<float>(i % 991) / 991.0f;
  }

  add_vectors<<<static_cast<unsigned int>(blocks), threads>>>(
      vectors.a, vectors.b, vectors.result, element_count);
  if (!check_cuda(cudaGetLastError(), "add_vectors") ||
      !check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) {
    return false;
  }
  bool correct = true;
  for (std::size_t i = 0; i < element_count; ++i) {
    const float expected = vectors.a[i] + vectors.b[i];
    if (!std::isfinite(vectors.result[i]) ||
        std::fabs(vectors.result[i] - expected) > 0.00001f) {
      std::cerr << "Mismatch at " << i << ": " << vectors.result[i]
                << ", expected " << expected << '\n';
      correct = false;
      break;
    }
  }
  return vectors.release() && correct;
}

}  // namespace vector_add

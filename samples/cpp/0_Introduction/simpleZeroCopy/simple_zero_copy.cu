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

#include "simple_zero_copy.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {

constexpr int kElements = 1048576;
constexpr std::size_t kBytes = kElements * sizeof(float);
constexpr int kSkip = 77;

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

class MappedMemory {
 public:
  ~MappedMemory() { release(); }

  bool allocate(bool generic) {
    generic_ = generic;
    if (generic) {
      constexpr std::size_t alignment = 4096;
      host_ = static_cast<float*>(std::aligned_alloc(alignment, kBytes));
      if (host_ == nullptr) {
        std::cerr << "aligned_alloc failed\n";
        return false;
      }
      if (!check_cuda(cudaHostRegister(host_, kBytes, cudaHostRegisterMapped),
                      "cudaHostRegister")) {
        return false;
      }
      registered_ = true;
    } else if (!check_cuda(cudaHostAlloc(&host_, kBytes, cudaHostAllocMapped),
                           "cudaHostAlloc")) {
      return false;
    }
    return check_cuda(cudaHostGetDevicePointer(&device_, host_, 0),
                      "cudaHostGetDevicePointer");
  }

  bool release() {
    if (host_ != nullptr) {
      if (generic_) {
        if (registered_) {
          if (!check_cuda(cudaHostUnregister(host_), "cudaHostUnregister")) {
            return false;
          }
          registered_ = false;
        }
        std::free(host_);
      } else {
        if (!check_cuda(cudaFreeHost(host_), "cudaFreeHost")) {
          return false;
        }
      }
      host_ = nullptr;
      device_ = nullptr;
    }
    return true;
  }

  float* host() const { return host_; }
  float* device() const { return device_; }

 private:
  float* host_ = nullptr;
  float* device_ = nullptr;
  bool generic_ = false;
  bool registered_ = false;
};

__global__ void add_vectors(const float* a, const float* b, float* result) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < kElements) {
    result[index] = a[index] + b[index];
  }
}

}  // namespace

namespace simple_zero_copy {

int run_demo(bool generic) {
  int device = 0;
  cudaDeviceProp properties{};
  if (!check_cuda(cudaGetDevice(&device), "cudaGetDevice") ||
      !check_cuda(cudaGetDeviceProperties(&properties, device),
                  "cudaGetDeviceProperties")) {
    return EXIT_FAILURE;
  }
  if (!properties.canMapHostMemory) {
    std::cout << "SKIPPED: device does not support mapped host memory\n";
    return kSkip;
  }
  if (generic) {
    int supported = 0;
    if (!check_cuda(cudaDeviceGetAttribute(&supported,
                                          cudaDevAttrHostRegisterSupported,
                                          device),
                    "cudaDeviceGetAttribute(host registration)")) {
      return EXIT_FAILURE;
    }
    if (!supported) {
      std::cout << "SKIPPED: device does not support host registration\n";
      return kSkip;
    }
  }

  MappedMemory a;
  MappedMemory b;
  MappedMemory result;
  if (!a.allocate(generic) || !b.allocate(generic) ||
      !result.allocate(generic)) {
    return EXIT_FAILURE;
  }
  for (int i = 0; i < kElements; ++i) {
    a.host()[i] = static_cast<float>(i % 997) / 997.0f;
    b.host()[i] = static_cast<float>(i % 991) / 991.0f;
  }
  constexpr int threads = 256;
  add_vectors<<<(kElements + threads - 1) / threads, threads>>>(
      a.device(), b.device(), result.device());
  bool ok = check_cuda(cudaGetLastError(), "add_vectors") &&
            check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  if (ok) {
    for (int i = 0; i < kElements; ++i) {
      const float expected = a.host()[i] + b.host()[i];
      if (!std::isfinite(result.host()[i]) ||
          std::fabs(result.host()[i] - expected) > 0.00001f) {
        std::cerr << "Mismatch at " << i << ": " << result.host()[i]
                  << ", expected " << expected << '\n';
        ok = false;
        break;
      }
    }
  }
  ok = result.release() && ok;
  ok = b.release() && ok;
  ok = a.release() && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_zero_copy

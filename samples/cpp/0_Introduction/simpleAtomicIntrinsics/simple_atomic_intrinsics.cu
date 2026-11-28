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

#include "simple_atomic_intrinsics.h"

#include <cuda/atomic>
#include <cuda/std/atomic>
#include <cuda_runtime.h>

#include <array>
#include <cstdlib>
#include <iostream>

namespace {

constexpr int kThreads = 65539;
constexpr int kBlock = 256;
constexpr int kSlots = 10;

enum class Operation { add, maximum, cas };
enum class Method { non_atomic, intrinsic, std_ref, cuda_ref };

bool check_cuda(cudaError_t status, const char* operation) {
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
    if (stop != nullptr) {
      ok = check_cuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)") && ok;
      stop = nullptr;
    }
    if (start != nullptr) {
      ok = check_cuda(cudaEventDestroy(start), "cudaEventDestroy(start)") && ok;
      start = nullptr;
    }
    if (values != nullptr) {
      ok = check_cuda(cudaFree(values), "cudaFree(values)") && ok;
      values = nullptr;
    }
    return ok;
  }

  int* values = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
};

template <Operation op, typename Ref>
__device__ void update_ref(Ref& ref, int index) {
  if constexpr (op == Operation::add) {
    ref.fetch_add(1);
  } else {
    int observed = ref.load();
    if constexpr (op == Operation::maximum) {
      while (observed < index && !ref.compare_exchange_weak(observed, index)) {
      }
    } else {
      while (!ref.compare_exchange_weak(observed, observed + 1)) {
      }
    }
  }
}

template <Operation op, Method method>
__global__ void update(int* values) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= kThreads) {
    return;
  }
  int* slot = &values[index % kSlots];
  if constexpr (method == Method::non_atomic) {
    if constexpr (op == Operation::maximum) {
      if (*slot < index) {
        *slot = index;
      }
    } else if constexpr (op == Operation::cas) {
      const int observed = *slot;
      if (*slot == observed) {
        *slot = observed + 1;
      }
    } else {
      *slot = *slot + 1;
    }
  } else if constexpr (method == Method::intrinsic) {
    if constexpr (op == Operation::add) {
      atomicAdd(slot, 1);
    } else if constexpr (op == Operation::maximum) {
      atomicMax(slot, index);
    } else {
      int observed = atomicAdd(slot, 0);
      int prior;
      do {
        prior = observed;
        observed = atomicCAS(slot, prior, prior + 1);
      } while (observed != prior);
    }
  } else if constexpr (method == Method::std_ref) {
    cuda::std::atomic_ref<int> ref(*slot);
    update_ref<op>(ref, index);
  } else {
    cuda::atomic_ref<int> ref(*slot);
    update_ref<op>(ref, index);
  }
}

template <Operation op, Method method>
bool run_case(Resources& resources, const char* operation, const char* name) {
  if (!check_cuda(cudaMemset(resources.values, 0, kSlots * sizeof(int)),
                  "cudaMemset") ||
      !check_cuda(cudaEventRecord(resources.start), "cudaEventRecord(start)")) {
    return false;
  }
  update<op, method><<<(kThreads + kBlock - 1) / kBlock, kBlock>>>(
      resources.values);
  if (!check_cuda(cudaGetLastError(), "update") ||
      !check_cuda(cudaEventRecord(resources.stop), "cudaEventRecord(stop)") ||
      !check_cuda(cudaEventSynchronize(resources.stop), "cudaEventSynchronize")) {
    return false;
  }
  float milliseconds = 0.0f;
  std::array<int, kSlots> values{};
  if (!check_cuda(cudaEventElapsedTime(&milliseconds, resources.start,
                                      resources.stop), "cudaEventElapsedTime") ||
      !check_cuda(cudaMemcpy(values.data(), resources.values, sizeof(values),
                             cudaMemcpyDeviceToHost), "cudaMemcpy")) {
    return false;
  }
  std::cout << operation << ' ' << name << " (" << milliseconds << " ms):";
  for (int i = 0; i < kSlots; ++i) {
    std::cout << ' ' << values[i];
  }
  std::cout << '\n';
  if constexpr (method != Method::non_atomic) {
    for (int i = 0; i < kSlots; ++i) {
      const int expected = op == Operation::maximum
                               ? kThreads - 1 - ((kThreads - 1 - i) % kSlots)
                               : 1 + (kThreads - 1 - i) / kSlots;
      if (values[i] != expected) {
        std::cerr << operation << ' ' << name << " slot " << i << ": "
                  << values[i] << ", expected " << expected << '\n';
        return false;
      }
    }
  }
  return true;
}

template <Operation op>
bool run_operation(Resources& resources, const char* name) {
  return run_case<op, Method::non_atomic>(resources, name, "non-atomic") &&
         run_case<op, Method::intrinsic>(resources, name, "intrinsic") &&
         run_case<op, Method::std_ref>(resources, name, "cuda::std::atomic_ref") &&
         run_case<op, Method::cuda_ref>(resources, name, "cuda::atomic_ref");
}

}  // namespace

namespace simple_atomic_intrinsics {

int run_demo() {
  Resources resources;
  if (!check_cuda(cudaMalloc(&resources.values, kSlots * sizeof(int)),
                  "cudaMalloc(values)") ||
      !check_cuda(cudaEventCreate(&resources.start), "cudaEventCreate(start)") ||
      !check_cuda(cudaEventCreate(&resources.stop), "cudaEventCreate(stop)")) {
    return EXIT_FAILURE;
  }
  bool ok = run_operation<Operation::add>(resources, "add") &&
            run_operation<Operation::maximum>(resources, "max") &&
            run_operation<Operation::cas>(resources, "CAS");
  ok = resources.release() && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_atomic_intrinsics

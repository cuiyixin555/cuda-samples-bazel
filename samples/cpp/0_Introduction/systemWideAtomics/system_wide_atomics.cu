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

#include "system_wide_atomics.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace {

constexpr int kGpuThreads = 16;
constexpr int kCpuThreads = 16;
constexpr int kIterations = 50;
constexpr int kSlots = 10;

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

__global__ void gpu_updates(unsigned int* values) {
  const unsigned int id = threadIdx.x;
  for (int i = 0; i < kIterations; ++i) {
    atomicAdd_system(&values[0], 10);
    atomicExch_system(&values[1], id);
    atomicMax_system(&values[2], id);
    atomicMin_system(&values[3], id);
    atomicInc_system(&values[4], 17);
    atomicDec_system(&values[5], 137);
    atomicCAS_system(&values[6], id - 1, id);
    atomicAnd_system(&values[7], 2 * id + 7);
    atomicOr_system(&values[8], 1u << id);
    atomicXor_system(&values[9], id);
  }
}

void cpu_updates(unsigned int* values) {
  for (unsigned int id = kGpuThreads; id < kGpuThreads + kCpuThreads; ++id) {
    for (int iteration = 0; iteration < kIterations; ++iteration) {
      __atomic_fetch_add(&values[0], 10u, __ATOMIC_SEQ_CST);
      __atomic_exchange_n(&values[1], id, __ATOMIC_SEQ_CST);
      unsigned int old = __atomic_load_n(&values[2], __ATOMIC_SEQ_CST);
      while (old < id &&
             !__atomic_compare_exchange_n(&values[2], &old, id, true,
                                          __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
      old = __atomic_load_n(&values[3], __ATOMIC_SEQ_CST);
      while (old > id &&
             !__atomic_compare_exchange_n(&values[3], &old, id, true,
                                          __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
      old = __atomic_load_n(&values[4], __ATOMIC_SEQ_CST);
      while (!__atomic_compare_exchange_n(&values[4], &old,
                                          old >= 17 ? 0u : old + 1, true,
                                          __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
      old = __atomic_load_n(&values[5], __ATOMIC_SEQ_CST);
      while (!__atomic_compare_exchange_n(&values[5], &old,
                                          old == 0 || old > 137 ? 137u : old - 1,
                                          true, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
      old = id - 1;
      __atomic_compare_exchange_n(&values[6], &old, id, false,
                                  __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
      __atomic_fetch_and(&values[7], 2 * id + 7, __ATOMIC_SEQ_CST);
      __atomic_fetch_or(&values[8], 1u << id, __ATOMIC_SEQ_CST);
      __atomic_fetch_xor(&values[9], id, __ATOMIC_SEQ_CST);
    }
  }
}

bool verify(const unsigned int* values) {
  constexpr unsigned int updates = (kGpuThreads + kCpuThreads) * kIterations;
  unsigned int expected_and = 0xff;
  unsigned int expected_xor = 0xff;
  for (unsigned int id = 0; id < kGpuThreads + kCpuThreads; ++id) {
    expected_and &= 2 * id + 7;
    for (int i = 0; i < kIterations; ++i) {
      expected_xor ^= id;
    }
  }
  const unsigned int expected[kSlots] = {
      updates * 10, 0, kGpuThreads + kCpuThreads - 1, 0,
      updates % 18, (138 - updates % 138) % 138, 0,
      expected_and, 0xffffffffu, expected_xor};
  for (int i = 0; i < kSlots; ++i) {
    const bool arbitrary_thread_id = i == 1 || i == 6;
    if ((arbitrary_thread_id && values[i] >= kGpuThreads + kCpuThreads) ||
        (!arbitrary_thread_id && values[i] != expected[i])) {
      std::cerr << "Slot " << i << ": got " << values[i];
      if (arbitrary_thread_id) {
        std::cerr << ", expected a thread ID below "
                  << kGpuThreads + kCpuThreads;
      } else {
        std::cerr << ", expected " << expected[i];
      }
      std::cerr << '\n';
      return false;
    }
  }
  return true;
}

}  // namespace

namespace system_wide_atomics {

int run_demo() {
  int device = 0;
  cudaDeviceProp properties{};
  if (!check_cuda(cudaGetDevice(&device), "cudaGetDevice") ||
      !check_cuda(cudaGetDeviceProperties(&properties, device),
                  "cudaGetDeviceProperties")) {
    return EXIT_FAILURE;
  }
  if (properties.major < 6 || !properties.managedMemory) {
    std::cout << "SKIPPED: requires SM 6.0 and managed memory\n";
    return 77;
  }
  unsigned int* values = nullptr;
  if (!check_cuda(cudaMallocManaged(&values, kSlots * sizeof(unsigned int)),
                  "cudaMallocManaged")) {
    return EXIT_FAILURE;
  }
  for (int i = 0; i < kSlots; ++i) {
    values[i] = 0;
  }
  values[7] = values[9] = 0xff;
  gpu_updates<<<1, kGpuThreads>>>(values);
  bool ok = check_cuda(cudaGetLastError(), "gpu_updates");
  if (ok && !properties.concurrentManagedAccess) {
    ok = check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(before CPU)");
  }
  if (ok) {
    cpu_updates(values);
    ok = check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  }
  if (ok) {
    ok = verify(values);
    std::cout << (properties.concurrentManagedAccess
                      ? "Concurrent CPU/GPU managed access supported\n"
                      : "CPU updates run after GPU synchronization\n");
  }
  ok = check_cuda(cudaFree(values), "cudaFree") && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace system_wide_atomics

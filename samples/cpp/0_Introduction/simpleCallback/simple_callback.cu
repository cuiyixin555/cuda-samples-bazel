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

#include "simple_callback.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <thread>

namespace {

constexpr int kElements = 100000;
constexpr int kId = 42;
constexpr int kThreads = 256;

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

struct Workload {
  int* host = nullptr;
  int* device = nullptr;
  cudaStream_t stream = nullptr;
  bool submitted = false;
  bool callback_ran = false;
  int mismatch = -1;
};

class Resources {
 public:
  ~Resources() { release(); }

  bool release() {
    bool ok = true;
    if (work.stream != nullptr) {
      ok = check_cuda(cudaStreamDestroy(work.stream), "cudaStreamDestroy") && ok;
      work.stream = nullptr;
    }
    if (work.device != nullptr) {
      ok = check_cuda(cudaFree(work.device), "cudaFree") && ok;
      work.device = nullptr;
    }
    if (work.host != nullptr) {
      ok = check_cuda(cudaFreeHost(work.host), "cudaFreeHost") && ok;
      work.host = nullptr;
    }
    return ok;
  }

  Workload work;
};

__global__ void increment(int* data) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < kElements) {
    ++data[index];
  }
}

void CUDART_CB verify(void* argument) {
  auto* work = static_cast<Workload*>(argument);
  for (int i = 0; i < kElements; ++i) {
    if (work->host[i] != kId + i + 1) {
      work->mismatch = i;
      break;
    }
  }
  work->callback_ran = true;
}

void submit(Workload* work, int device) {
  if (!check_cuda(cudaSetDevice(device), "cudaSetDevice")) {
    return;
  }
  for (int i = 0; i < kElements; ++i) {
    work->host[i] = kId + i;
  }
  constexpr std::size_t bytes = kElements * sizeof(int);
  if (!check_cuda(cudaMemcpyAsync(work->device, work->host, bytes,
                                 cudaMemcpyHostToDevice, work->stream),
                  "cudaMemcpyAsync(host-to-device)")) {
    return;
  }
  increment<<<(kElements + kThreads - 1) / kThreads, kThreads, 0,
              work->stream>>>(work->device);
  if (!check_cuda(cudaGetLastError(), "increment") ||
      !check_cuda(cudaMemcpyAsync(work->host, work->device, bytes,
                                 cudaMemcpyDeviceToHost, work->stream),
                  "cudaMemcpyAsync(device-to-host)") ||
      !check_cuda(cudaLaunchHostFunc(work->stream, verify, work),
                  "cudaLaunchHostFunc")) {
    return;
  }
  work->submitted = true;
}

}  // namespace

namespace simple_callback {

int run_demo() {
  int device = 0;
  Resources resources;
  Workload& work = resources.work;
  constexpr std::size_t bytes = kElements * sizeof(int);
  if (!check_cuda(cudaGetDevice(&device), "cudaGetDevice") ||
      !check_cuda(cudaMallocHost(&work.host, bytes), "cudaMallocHost") ||
      !check_cuda(cudaMalloc(&work.device, bytes), "cudaMalloc") ||
      !check_cuda(cudaStreamCreate(&work.stream), "cudaStreamCreate")) {
    return EXIT_FAILURE;
  }

  std::thread worker(submit, &work, device);
  worker.join();
  const bool synchronized =
      check_cuda(cudaStreamSynchronize(work.stream), "cudaStreamSynchronize");
  bool ok = work.submitted && synchronized;
  if (ok && !work.callback_ran) {
    std::cerr << "Stream callback did not run\n";
    ok = false;
  }
  if (ok && work.mismatch >= 0) {
    std::cerr << "Mismatch at " << work.mismatch << ": "
              << work.host[work.mismatch] << ", expected "
              << kId + work.mismatch + 1 << '\n';
    ok = false;
  }
  ok = resources.release() && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_callback

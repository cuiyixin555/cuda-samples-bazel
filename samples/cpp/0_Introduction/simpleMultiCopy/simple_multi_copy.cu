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

#include "simple_multi_copy.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdlib>
#include <iostream>

namespace {

constexpr int kStreams = 4;
constexpr int kFrames = 10;
constexpr int kElements = 131075;
constexpr int kThreads = 256;
constexpr std::size_t kBytes = kElements * sizeof(int);

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

struct Slot {
  int* host_input = nullptr;
  int* host_output = nullptr;
  int* device_input = nullptr;
  int* device_output = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t done = nullptr;
  int frame = -1;
};

class Resources {
 public:
  ~Resources() { release(); }

  bool initialize() {
    if (!check_cuda(cudaStreamCreateWithFlags(&control, cudaStreamNonBlocking),
                    "cudaStreamCreate(control)") ||
        !check_cuda(cudaEventCreate(&start), "cudaEventCreate(start)") ||
        !check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)")) {
      return false;
    }
    for (Slot& slot : slots) {
      if (!check_cuda(cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking),
                      "cudaStreamCreate(worker)") ||
          !check_cuda(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming),
                      "cudaEventCreate(done)") ||
          !check_cuda(cudaMallocHost(&slot.host_input, kBytes), "cudaMallocHost(input)") ||
          !check_cuda(cudaMallocHost(&slot.host_output, kBytes), "cudaMallocHost(output)") ||
          !check_cuda(cudaMalloc(&slot.device_input, kBytes), "cudaMalloc(input)") ||
          !check_cuda(cudaMalloc(&slot.device_output, kBytes), "cudaMalloc(output)")) {
        return false;
      }
    }
    return true;
  }

  bool release() {
    bool ok = true;
    for (Slot& slot : slots) {
      if (slot.stream != nullptr) {
        ok = check_cuda(cudaStreamSynchronize(slot.stream),
                        "cudaStreamSynchronize(worker)") && ok;
      }
      if (slot.device_output != nullptr) {
        ok = check_cuda(cudaFree(slot.device_output), "cudaFree(output)") && ok;
        slot.device_output = nullptr;
      }
      if (slot.device_input != nullptr) {
        ok = check_cuda(cudaFree(slot.device_input), "cudaFree(input)") && ok;
        slot.device_input = nullptr;
      }
      if (slot.host_output != nullptr) {
        ok = check_cuda(cudaFreeHost(slot.host_output), "cudaFreeHost(output)") && ok;
        slot.host_output = nullptr;
      }
      if (slot.host_input != nullptr) {
        ok = check_cuda(cudaFreeHost(slot.host_input), "cudaFreeHost(input)") && ok;
        slot.host_input = nullptr;
      }
      if (slot.done != nullptr) {
        ok = check_cuda(cudaEventDestroy(slot.done), "cudaEventDestroy(done)") && ok;
        slot.done = nullptr;
      }
      if (slot.stream != nullptr) {
        ok = check_cuda(cudaStreamDestroy(slot.stream), "cudaStreamDestroy(worker)") && ok;
        slot.stream = nullptr;
      }
    }
    if (control != nullptr) {
      ok = check_cuda(cudaStreamSynchronize(control), "cudaStreamSynchronize(control)") && ok;
      ok = check_cuda(cudaStreamDestroy(control), "cudaStreamDestroy(control)") && ok;
      control = nullptr;
    }
    if (stop != nullptr) {
      ok = check_cuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)") && ok;
      stop = nullptr;
    }
    if (start != nullptr) {
      ok = check_cuda(cudaEventDestroy(start), "cudaEventDestroy(start)") && ok;
      start = nullptr;
    }
    return ok;
  }

  std::array<Slot, kStreams> slots{};
  cudaStream_t control = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
};

__global__ void increment(const int* input, int* output) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < kElements) {
    output[index] = input[index] + 1;
  }
}

bool verify(const Slot& slot) {
  for (int i = 0; i < kElements; ++i) {
    const int expected = slot.frame * 17 + i % 251 + 1;
    if (slot.host_output[i] != expected) {
      std::cerr << "Frame " << slot.frame << ", element " << i << ": "
                << slot.host_output[i] << ", expected " << expected << '\n';
      return false;
    }
  }
  return true;
}

bool run_pipeline(Resources& resources, int stream_count) {
  for (Slot& slot : resources.slots) {
    slot.frame = -1;
  }
  if (!check_cuda(cudaEventRecord(resources.start, resources.control),
                  "cudaEventRecord(start)")) {
    return false;
  }
  for (int i = 0; i < stream_count; ++i) {
    if (!check_cuda(cudaStreamWaitEvent(resources.slots[i].stream,
                                       resources.start, 0),
                    "cudaStreamWaitEvent(start)")) {
      return false;
    }
  }
  for (int frame = 0; frame < kFrames; ++frame) {
    Slot& slot = resources.slots[frame % stream_count];
    if (slot.frame >= 0 &&
        (!check_cuda(cudaEventSynchronize(slot.done), "cudaEventSynchronize(done)") ||
         !verify(slot))) {
      return false;
    }
    for (int i = 0; i < kElements; ++i) {
      slot.host_input[i] = frame * 17 + i % 251;
    }
    slot.frame = frame;
    if (!check_cuda(cudaMemcpyAsync(slot.device_input, slot.host_input, kBytes,
                                   cudaMemcpyHostToDevice, slot.stream),
                    "cudaMemcpyAsync(input)")) {
      return false;
    }
    increment<<<(kElements + kThreads - 1) / kThreads, kThreads, 0, slot.stream>>>(
        slot.device_input, slot.device_output);
    if (!check_cuda(cudaGetLastError(), "increment") ||
        !check_cuda(cudaMemcpyAsync(slot.host_output, slot.device_output, kBytes,
                                   cudaMemcpyDeviceToHost, slot.stream),
                    "cudaMemcpyAsync(output)") ||
        !check_cuda(cudaEventRecord(slot.done, slot.stream), "cudaEventRecord(done)")) {
      return false;
    }
  }
  for (int i = 0; i < stream_count; ++i) {
    if (!check_cuda(cudaStreamWaitEvent(resources.control, resources.slots[i].done, 0),
                    "cudaStreamWaitEvent(done)")) {
      return false;
    }
  }
  if (!check_cuda(cudaEventRecord(resources.stop, resources.control),
                  "cudaEventRecord(stop)") ||
      !check_cuda(cudaEventSynchronize(resources.stop), "cudaEventSynchronize(stop)")) {
    return false;
  }
  for (int i = 0; i < stream_count; ++i) {
    if (!verify(resources.slots[i])) {
      return false;
    }
  }
  float milliseconds = 0;
  if (!check_cuda(cudaEventElapsedTime(&milliseconds, resources.start,
                                      resources.stop), "cudaEventElapsedTime")) {
    return false;
  }
  std::cout << stream_count << " stream(s), " << kFrames << " frames: "
            << milliseconds << " ms\n";
  return true;
}

}  // namespace

namespace simple_multi_copy {

int run_demo() {
  Resources resources;
  if (!resources.initialize()) {
    return EXIT_FAILURE;
  }
  Slot& warmup = resources.slots[0];
  bool ok = check_cuda(cudaMemsetAsync(warmup.device_input, 0, kBytes, warmup.stream),
                       "cudaMemsetAsync(warmup)");
  if (ok) {
    increment<<<(kElements + kThreads - 1) / kThreads, kThreads, 0, warmup.stream>>>(
        warmup.device_input, warmup.device_output);
    ok = check_cuda(cudaGetLastError(), "increment(warmup)") &&
         check_cuda(cudaStreamSynchronize(warmup.stream), "cudaStreamSynchronize(warmup)");
  }
  ok = ok && run_pipeline(resources, 1) && run_pipeline(resources, kStreams);
  ok = resources.release() && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_multi_copy

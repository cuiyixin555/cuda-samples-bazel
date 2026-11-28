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

#include "simple_streams.h"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {

constexpr int kStreams = 4;
constexpr int kElements = 1048581;
constexpr int kThreads = 256;
constexpr std::size_t kBytes = kElements * sizeof(float);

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

  bool initialize() {
    if (!check_cuda(cudaMallocHost(&input, kBytes), "cudaMallocHost(input)") ||
        !check_cuda(cudaMallocHost(&output, kBytes), "cudaMallocHost(output)") ||
        !check_cuda(cudaMalloc(&device_input, kBytes), "cudaMalloc(input)") ||
        !check_cuda(cudaMalloc(&device_output, kBytes), "cudaMalloc(output)") ||
        !check_cuda(cudaStreamCreateWithFlags(&control, cudaStreamNonBlocking),
                    "cudaStreamCreate(control)") ||
        !check_cuda(cudaEventCreate(&start), "cudaEventCreate(start)") ||
        !check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)")) {
      return false;
    }
    for (int i = 0; i < kStreams; ++i) {
      if (!check_cuda(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking),
                      "cudaStreamCreate(worker)") ||
          !check_cuda(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming),
                      "cudaEventCreate(done)")) {
        return false;
      }
    }
    return true;
  }

  bool release() {
    bool ok = true;
    for (int i = 0; i < kStreams; ++i) {
      if (streams[i] != nullptr) {
        ok = check_cuda(cudaStreamDestroy(streams[i]), "cudaStreamDestroy(worker)") && ok;
        streams[i] = nullptr;
      }
      if (done[i] != nullptr) {
        ok = check_cuda(cudaEventDestroy(done[i]), "cudaEventDestroy(done)") && ok;
        done[i] = nullptr;
      }
    }
    if (control != nullptr) {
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
    if (device_output != nullptr) {
      ok = check_cuda(cudaFree(device_output), "cudaFree(output)") && ok;
      device_output = nullptr;
    }
    if (device_input != nullptr) {
      ok = check_cuda(cudaFree(device_input), "cudaFree(input)") && ok;
      device_input = nullptr;
    }
    if (output != nullptr) {
      ok = check_cuda(cudaFreeHost(output), "cudaFreeHost(output)") && ok;
      output = nullptr;
    }
    if (input != nullptr) {
      ok = check_cuda(cudaFreeHost(input), "cudaFreeHost(input)") && ok;
      input = nullptr;
    }
    return ok;
  }

  float* input = nullptr;
  float* output = nullptr;
  float* device_input = nullptr;
  float* device_output = nullptr;
  cudaStream_t control = nullptr;
  std::array<cudaStream_t, kStreams> streams{};
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  std::array<cudaEvent_t, kStreams> done{};
};

__global__ void square(const float* input, float* output, int size) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < size) {
    output[index] = input[index] * input[index];
  }
}

bool run_mode(Resources& resources, int stream_count) {
  for (int i = 0; i < kElements; ++i) {
    resources.output[i] = -1.0f;
  }
  if (!check_cuda(cudaEventRecord(resources.start, resources.control),
                  "cudaEventRecord(start)")) {
    return false;
  }
  for (int i = 0; i < stream_count; ++i) {
    const int begin = kElements * i / stream_count;
    const int end = kElements * (i + 1) / stream_count;
    const int count = end - begin;
    const std::size_t bytes = count * sizeof(float);
    const cudaStream_t stream = resources.streams[i];
    if (!check_cuda(cudaStreamWaitEvent(stream, resources.start, 0),
                    "cudaStreamWaitEvent(start)") ||
        !check_cuda(cudaMemcpyAsync(resources.device_input + begin,
                                   resources.input + begin, bytes,
                                   cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(host-to-device)")) {
      return false;
    }
    square<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        resources.device_input + begin, resources.device_output + begin, count);
    if (!check_cuda(cudaGetLastError(), "square") ||
        !check_cuda(cudaMemcpyAsync(resources.output + begin,
                                   resources.device_output + begin, bytes,
                                   cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync(device-to-host)") ||
        !check_cuda(cudaEventRecord(resources.done[i], stream),
                    "cudaEventRecord(done)") ||
        !check_cuda(cudaStreamWaitEvent(resources.control, resources.done[i], 0),
                    "cudaStreamWaitEvent(done)")) {
      return false;
    }
  }
  if (!check_cuda(cudaEventRecord(resources.stop, resources.control),
                  "cudaEventRecord(stop)") ||
      !check_cuda(cudaEventSynchronize(resources.stop), "cudaEventSynchronize")) {
    return false;
  }
  float milliseconds = 0;
  if (!check_cuda(cudaEventElapsedTime(&milliseconds, resources.start,
                                      resources.stop), "cudaEventElapsedTime")) {
    return false;
  }
  for (int i = 0; i < kElements; ++i) {
    const float expected = resources.input[i] * resources.input[i];
    if (!std::isfinite(resources.output[i]) || resources.output[i] != expected) {
      std::cerr << "Mismatch at " << i << ": " << resources.output[i]
                << ", expected " << expected << '\n';
      return false;
    }
  }
  std::cout << stream_count << " stream(s): " << milliseconds << " ms\n";
  return true;
}

}  // namespace

namespace simple_streams {

int run_demo() {
  Resources resources;
  if (!resources.initialize()) {
    return EXIT_FAILURE;
  }
  for (int i = 0; i < kElements; ++i) {
    resources.input[i] = static_cast<float>(i % 1024) / 16.0f;
  }
  bool ok = run_mode(resources, 1) && run_mode(resources, kStreams);
  ok = resources.release() && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_streams

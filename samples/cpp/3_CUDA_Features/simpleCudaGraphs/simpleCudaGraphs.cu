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

#include "simpleCudaGraphs.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>

namespace {

bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  return false;
}

__global__ void transform(const float* input, float* output, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) output[index] = input[index] * 3.0f + 2.0f;
}

bool verify(const float* output, const float* input, int count,
            const char* label) {
  for (int i = 0; i < count; ++i) {
    const float expected = input[i] * 3.0f + 2.0f;
    if (std::fabs(output[i] - expected) > 1.0e-6f) {
      std::fprintf(stderr, "%s mismatch at %d: got %.7g expected %.7g\n",
                   label, i, output[i], expected);
      return false;
    }
  }
  return true;
}

}  // namespace

int simple_cuda_graphs::run_demo() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    cudaGetLastError();
    return 77;
  }
  constexpr int kCount = 1 << 16;
  constexpr size_t kBytes = kCount * sizeof(float);
  float* input = nullptr;
  float* explicit_output = nullptr;
  float* captured_output = nullptr;
  float* device_input = nullptr;
  float* device_output = nullptr;
  cudaGraph_t explicit_graph = nullptr;
  cudaGraphExec_t explicit_executable = nullptr;
  cudaGraph_t captured_graph = nullptr;
  cudaGraphExec_t captured_executable = nullptr;
  cudaStream_t stream = nullptr;
  bool passed = false;

  if (!check(cudaHostAlloc(&input, kBytes, cudaHostAllocDefault),
             "cudaHostAlloc(input)") ||
      !check(cudaHostAlloc(&explicit_output, kBytes, cudaHostAllocDefault),
             "cudaHostAlloc(explicit output)") ||
      !check(cudaHostAlloc(&captured_output, kBytes, cudaHostAllocDefault),
             "cudaHostAlloc(captured output)") ||
      !check(cudaMalloc(&device_input, kBytes), "cudaMalloc(input)") ||
      !check(cudaMalloc(&device_output, kBytes), "cudaMalloc(output)")) {
    goto cleanup;
  }
  for (int i = 0; i < kCount; ++i) input[i] = static_cast<float>(i % 997) * 0.125f;

  if (!check(cudaGraphCreate(&explicit_graph, 0), "cudaGraphCreate(explicit)")) {
    goto cleanup;
  }
  {
    cudaGraphNode_t copy_in{};
    cudaGraphNode_t compute{};
    cudaGraphNode_t copy_out{};
    if (!check(cudaGraphAddMemcpyNode1D(&copy_in, explicit_graph, nullptr, 0,
                                        device_input, input, kBytes,
                                        cudaMemcpyHostToDevice),
               "cudaGraphAddMemcpyNode1D(input)")) {
      goto cleanup;
    }
    int count = kCount;
    void* kernel_arguments[] = {&device_input, &device_output, &count};
    cudaKernelNodeParams kernel{};
    kernel.func = reinterpret_cast<void*>(transform);
    kernel.gridDim = dim3((kCount + 255) / 256);
    kernel.blockDim = dim3(256);
    kernel.kernelParams = kernel_arguments;
    if (!check(cudaGraphAddKernelNode(&compute, explicit_graph, &copy_in, 1,
                                      &kernel),
               "cudaGraphAddKernelNode") ||
        !check(cudaGraphAddMemcpyNode1D(&copy_out, explicit_graph, &compute, 1,
                                        explicit_output, device_output, kBytes,
                                        cudaMemcpyDeviceToHost),
               "cudaGraphAddMemcpyNode1D(output)") ||
        !check(cudaGraphInstantiate(&explicit_executable, explicit_graph,
                                   nullptr, nullptr, 0),
               "cudaGraphInstantiate(explicit)")) {
      goto cleanup;
    }
  }
  if (!check(cudaGraphLaunch(explicit_executable, nullptr),
             "cudaGraphLaunch(explicit)") ||
      !check(cudaDeviceSynchronize(), "cudaDeviceSynchronize(explicit)") ||
      !verify(explicit_output, input, kCount, "Explicit graph")) {
    goto cleanup;
  }

  if (!check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags") ||
      !check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
             "cudaStreamBeginCapture")) {
    goto cleanup;
  }
  if (!check(cudaMemcpyAsync(device_input, input, kBytes, cudaMemcpyHostToDevice,
                             stream),
             "cudaMemcpyAsync(input)")) {
    cudaStreamEndCapture(stream, &captured_graph);
    goto cleanup;
  }
  transform<<<(kCount + 255) / 256, 256, 0, stream>>>(device_input,
                                                       device_output, kCount);
  if (!check(cudaGetLastError(), "transform(capture)") ||
      !check(cudaMemcpyAsync(captured_output, device_output, kBytes,
                             cudaMemcpyDeviceToHost, stream),
             "cudaMemcpyAsync(output)") ||
      !check(cudaStreamEndCapture(stream, &captured_graph),
             "cudaStreamEndCapture") ||
      !check(cudaGraphInstantiate(&captured_executable, captured_graph,
                                  nullptr, nullptr, 0),
             "cudaGraphInstantiate(capture)") ||
      !check(cudaGraphLaunch(captured_executable, stream),
             "cudaGraphLaunch(capture)") ||
      !check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(capture)") ||
      !verify(captured_output, input, kCount, "Captured graph")) {
    goto cleanup;
  }
  passed = true;
  std::printf("Explicit graph and stream-captured graph both validated %d values.\n",
              kCount);

cleanup:
  if (stream) check(cudaStreamDestroy(stream), "cudaStreamDestroy");
  if (captured_executable)
    check(cudaGraphExecDestroy(captured_executable), "cudaGraphExecDestroy(capture)");
  if (captured_graph) check(cudaGraphDestroy(captured_graph), "cudaGraphDestroy(capture)");
  if (explicit_executable)
    check(cudaGraphExecDestroy(explicit_executable), "cudaGraphExecDestroy(explicit)");
  if (explicit_graph) check(cudaGraphDestroy(explicit_graph), "cudaGraphDestroy(explicit)");
  if (device_input) check(cudaFree(device_input), "cudaFree(input)");
  if (device_output) check(cudaFree(device_output), "cudaFree(output)");
  if (input) check(cudaFreeHost(input), "cudaFreeHost(input)");
  if (explicit_output) check(cudaFreeHost(explicit_output), "cudaFreeHost(explicit)");
  if (captured_output) check(cudaFreeHost(captured_output), "cudaFreeHost(captured)");
  return passed ? 0 : 1;
}

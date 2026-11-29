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

#include "graphMemoryNodes.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>

namespace {

bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  return false;
}

bool graph_memory_supported(int device) {
  int driver = 0;
  int pools = 0;
  return cudaDriverGetVersion(&driver) == cudaSuccess && driver >= 11040 &&
         cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, device) ==
             cudaSuccess &&
         pools != 0;
}

__global__ void negate_square(const float* input, float* output, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) output[index] = -(input[index] * input[index]);
}

}  // namespace

int graph_memory_nodes::run_demo() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    cudaGetLastError();
    return 77;
  }
  int device = 0;
  if (!check(cudaGetDevice(&device), "cudaGetDevice")) return 1;
  if (!graph_memory_supported(device)) {
    std::fprintf(stderr, "Device or driver does not support CUDA graph memory nodes.\n");
    return 77;
  }

  constexpr int kCount = 1 << 16;
  constexpr size_t kBytes = kCount * sizeof(float);
  float* host_input = nullptr;
  float* host_output = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaStream_t stream = nullptr;
  bool passed = false;
  if (!check(cudaHostAlloc(&host_input, kBytes, cudaHostAllocDefault),
             "cudaHostAlloc(input)") ||
      !check(cudaHostAlloc(&host_output, kBytes, cudaHostAllocDefault),
             "cudaHostAlloc(output)") ||
      !check(cudaGraphCreate(&graph, 0), "cudaGraphCreate")) {
    goto cleanup;
  }
  for (int i = 0; i < kCount; ++i) {
    host_input[i] = static_cast<float>(i % 101) * 0.125f - 3.0f;
  }

  {
    cudaMemAllocNodeParams input_allocation{};
    input_allocation.bytesize = kBytes;
    input_allocation.poolProps.allocType = cudaMemAllocationTypePinned;
    input_allocation.poolProps.location.type = cudaMemLocationTypeDevice;
    input_allocation.poolProps.location.id = device;
    cudaMemAllocNodeParams output_allocation = input_allocation;
    cudaGraphNode_t allocate_input{};
    cudaGraphNode_t allocate_output{};
    cudaGraphNode_t copy_input{};
    cudaGraphNode_t compute{};
    cudaGraphNode_t copy_output{};
    cudaGraphNode_t free_input{};
    cudaGraphNode_t free_output{};

    if (!check(cudaGraphAddMemAllocNode(&allocate_input, graph, nullptr, 0,
                                        &input_allocation),
               "cudaGraphAddMemAllocNode(input)") ||
        !check(cudaGraphAddMemAllocNode(&allocate_output, graph, nullptr, 0,
                                        &output_allocation),
               "cudaGraphAddMemAllocNode(output)")) {
      goto cleanup;
    }
    float* device_input = static_cast<float*>(input_allocation.dptr);
    float* device_output = static_cast<float*>(output_allocation.dptr);
    int count = kCount;
    void* kernel_arguments[] = {&device_input, &device_output, &count};
    cudaKernelNodeParams kernel{};
    kernel.func = reinterpret_cast<void*>(negate_square);
    kernel.gridDim = dim3((kCount + 255) / 256);
    kernel.blockDim = dim3(256);
    kernel.kernelParams = kernel_arguments;
    if (!check(cudaGraphAddMemcpyNode1D(&copy_input, graph, &allocate_input, 1,
                                        device_input, host_input, kBytes,
                                        cudaMemcpyHostToDevice),
               "cudaGraphAddMemcpyNode1D(input)")) {
      goto cleanup;
    }
    const cudaGraphNode_t kernel_dependencies[] = {allocate_input,
                                                    allocate_output, copy_input};
    if (!check(cudaGraphAddKernelNode(&compute, graph, kernel_dependencies, 3,
                                      &kernel),
               "cudaGraphAddKernelNode") ||
        !check(cudaGraphAddMemcpyNode1D(&copy_output, graph, &compute, 1,
                                        host_output, device_output, kBytes,
                                        cudaMemcpyDeviceToHost),
               "cudaGraphAddMemcpyNode1D(output)") ||
        !check(cudaGraphAddMemFreeNode(&free_input, graph, &compute, 1,
                                       device_input),
               "cudaGraphAddMemFreeNode(input)") ||
        !check(cudaGraphAddMemFreeNode(&free_output, graph, &copy_output, 1,
                                       device_output),
               "cudaGraphAddMemFreeNode(output)") ||
        !check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
               "cudaGraphInstantiate")) {
      goto cleanup;
    }
  }

  if (!check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags") ||
      !check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch") ||
      !check(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) {
    goto cleanup;
  }
  passed = true;
  for (int i = 0; i < kCount; ++i) {
    const float expected = -(host_input[i] * host_input[i]);
    if (std::fabs(host_output[i] - expected) > 1.0e-6f) {
      std::fprintf(stderr, "Output mismatch at %d: got %.7g expected %.7g\n", i,
                   host_output[i], expected);
      passed = false;
      break;
    }
  }
  if (passed) std::printf("Explicit graph memory nodes produced %d validated results.\n",
                          kCount);

cleanup:
  if (stream) check(cudaStreamDestroy(stream), "cudaStreamDestroy");
  if (executable) check(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy");
  if (graph) check(cudaGraphDestroy(graph), "cudaGraphDestroy");
  if (host_input) check(cudaFreeHost(host_input), "cudaFreeHost(input)");
  if (host_output) check(cudaFreeHost(host_output), "cudaFreeHost(output)");
  return passed ? 0 : 1;
}

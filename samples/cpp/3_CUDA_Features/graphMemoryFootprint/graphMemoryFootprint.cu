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

#include "graphMemoryFootprint.h"

#include <cuda_runtime.h>

#include <cstdio>

namespace {

bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  return false;
}

__global__ void fill_values(float* output, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) output[index] = static_cast<float>(index) + 0.5f;
}

bool graph_memory_supported(int device) {
  int driver = 0;
  int pools = 0;
  return cudaDriverGetVersion(&driver) == cudaSuccess && driver >= 11040 &&
         cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, device) ==
             cudaSuccess &&
         pools != 0;
}

cudaMemAllocNodeParams allocation_params(int device, size_t bytes) {
  cudaMemAllocNodeParams params{};
  params.bytesize = bytes;
  params.poolProps.allocType = cudaMemAllocationTypePinned;
  params.poolProps.location.type = cudaMemLocationTypeDevice;
  params.poolProps.location.id = device;
  return params;
}

}  // namespace

int graph_memory_footprint::run_demo() {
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

  constexpr int kCount = 1 << 18;
  constexpr size_t kBytes = kCount * sizeof(float);
  float* host_output = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaStream_t stream = nullptr;
  bool passed = false;
  if (!check(cudaHostAlloc(&host_output, kBytes, cudaHostAllocDefault),
             "cudaHostAlloc") ||
      !check(cudaGraphCreate(&graph, 0), "cudaGraphCreate")) {
    goto cleanup;
  }

  {
    cudaMemAllocNodeParams first_allocation = allocation_params(device, kBytes);
    cudaMemAllocNodeParams second_allocation = allocation_params(device, kBytes);
    cudaGraphNode_t first_allocation_node{};
    cudaGraphNode_t first_kernel_node{};
    cudaGraphNode_t first_free_node{};
    cudaGraphNode_t second_allocation_node{};
    cudaGraphNode_t second_kernel_node{};
    cudaGraphNode_t copy_node{};
    cudaGraphNode_t second_free_node{};
    if (!check(cudaGraphAddMemAllocNode(&first_allocation_node, graph, nullptr, 0,
                                        &first_allocation),
               "cudaGraphAddMemAllocNode(first)")) {
      goto cleanup;
    }

    float* first_buffer = static_cast<float*>(first_allocation.dptr);
    int count = kCount;
    void* first_kernel_arguments[] = {&first_buffer, &count};
    cudaKernelNodeParams first_kernel{};
    first_kernel.func = reinterpret_cast<void*>(fill_values);
    first_kernel.gridDim = dim3((kCount + 255) / 256);
    first_kernel.blockDim = dim3(256);
    first_kernel.kernelParams = first_kernel_arguments;
    if (!check(cudaGraphAddKernelNode(&first_kernel_node, graph,
                                      &first_allocation_node, 1, &first_kernel),
               "cudaGraphAddKernelNode(first)") ||
        !check(cudaGraphAddMemFreeNode(&first_free_node, graph, &first_kernel_node,
                                       1, first_buffer),
               "cudaGraphAddMemFreeNode(first)") ||
        !check(cudaGraphAddMemAllocNode(&second_allocation_node, graph,
                                        &first_free_node, 1, &second_allocation),
               "cudaGraphAddMemAllocNode(second)")) {
      goto cleanup;
    }

    float* second_buffer = static_cast<float*>(second_allocation.dptr);
    if (first_buffer != second_buffer) {
      std::fprintf(stderr,
                   "Sequential graph allocations did not reuse the virtual address.\n");
      goto cleanup;
    }
    void* second_kernel_arguments[] = {&second_buffer, &count};
    cudaKernelNodeParams second_kernel{};
    second_kernel.func = reinterpret_cast<void*>(fill_values);
    second_kernel.gridDim = dim3((kCount + 255) / 256);
    second_kernel.blockDim = dim3(256);
    second_kernel.kernelParams = second_kernel_arguments;
    if (!check(cudaGraphAddKernelNode(&second_kernel_node, graph,
                                      &second_allocation_node, 1, &second_kernel),
               "cudaGraphAddKernelNode(second)") ||
        !check(cudaGraphAddMemcpyNode1D(&copy_node, graph, &second_kernel_node, 1,
                                        host_output, second_buffer, kBytes,
                                        cudaMemcpyDeviceToHost),
               "cudaGraphAddMemcpyNode1D") ||
        !check(cudaGraphAddMemFreeNode(&second_free_node, graph, &copy_node, 1,
                                       second_buffer),
               "cudaGraphAddMemFreeNode(second)") ||
        !check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
               "cudaGraphInstantiate")) {
      goto cleanup;
    }
  }

  {
    size_t before = 0;
    size_t after = 0;
    if (!check(cudaDeviceGetGraphMemAttribute(
                   device, cudaGraphMemAttrReservedMemCurrent, &before),
               "cudaDeviceGetGraphMemAttribute(before)") ||
        !check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags") ||
        !check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch") ||
        !check(cudaStreamSynchronize(stream), "cudaStreamSynchronize") ||
        !check(cudaDeviceGetGraphMemAttribute(
                   device, cudaGraphMemAttrReservedMemCurrent, &after),
               "cudaDeviceGetGraphMemAttribute(after)")) {
      goto cleanup;
    }
    passed = true;
    for (int i = 0; i < kCount; ++i) {
      const float expected = static_cast<float>(i) + 0.5f;
      if (host_output[i] != expected) {
        std::fprintf(stderr, "Output mismatch at %d: got %.7g expected %.7g\n",
                     i, host_output[i], expected);
        passed = false;
        break;
      }
    }
    std::printf("Sequential graph allocations reused one virtual address. "
                "Reserved footprint: %zu bytes before, %zu bytes after launch.\n",
                before, after);
  }

cleanup:
  if (stream) check(cudaStreamDestroy(stream), "cudaStreamDestroy");
  if (executable) check(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy");
  if (graph) check(cudaGraphDestroy(graph), "cudaGraphDestroy");
  if (host_output) check(cudaFreeHost(host_output), "cudaFreeHost");
  return passed ? 0 : 1;
}

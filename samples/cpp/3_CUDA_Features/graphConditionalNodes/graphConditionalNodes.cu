/* Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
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

#include "graphConditionalNodes.h"

#include <cuda_runtime.h>

#include <cstdio>

namespace {

bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  return false;
}

__global__ void set_condition(const int* flag, cudaGraphConditionalHandle handle) {
  cudaGraphSetConditional(handle, static_cast<unsigned int>(*flag != 0));
}

__global__ void selected_branch(int* result) { atomicAdd(result, 1); }

}  // namespace

int graph_conditional_nodes::run_demo() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    cudaGetLastError();
    return 77;
  }
  int driver_version = 0;
  if (!check(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion")) return 1;
  if (driver_version < 12030) {
    std::fprintf(stderr, "Conditional graph nodes require CUDA 12.3 or newer.\n");
    return 77;
  }

  int* flag = nullptr;
  int* result = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaGraphConditionalHandle handle{};
  bool passed = false;
  if (!check(cudaMalloc(&flag, sizeof(int)), "cudaMalloc(flag)") ||
      !check(cudaMalloc(&result, sizeof(int)), "cudaMalloc(result)") ||
      !check(cudaGraphCreate(&graph, 0), "cudaGraphCreate")) {
    goto cleanup;
  }

  if (!check(cudaGraphConditionalHandleCreate(&handle, graph, 0, 0),
             "cudaGraphConditionalHandleCreate")) {
    goto cleanup;
  }
  {
    cudaGraphNode_t condition_node{};
    cudaGraphNode_t conditional_node{};
    cudaGraphNodeParams kernel_params{};
    kernel_params.type = cudaGraphNodeTypeKernel;
    kernel_params.kernel.func = reinterpret_cast<void*>(set_condition);
    kernel_params.kernel.gridDim = dim3(1);
    kernel_params.kernel.blockDim = dim3(1);
    void* kernel_arguments[] = {&flag, &handle};
    kernel_params.kernel.kernelParams = kernel_arguments;
    if (!check(cudaGraphAddNode(&condition_node, graph, nullptr, nullptr, 0,
                                &kernel_params),
               "cudaGraphAddNode(condition kernel)")) {
      goto cleanup;
    }

    cudaGraphNodeParams conditional_params{};
    conditional_params.type = cudaGraphNodeTypeConditional;
    conditional_params.conditional.handle = handle;
    conditional_params.conditional.type = cudaGraphCondTypeIf;
    conditional_params.conditional.size = 1;
    if (!check(cudaGraphAddNode(&conditional_node, graph, &condition_node,
                                nullptr, 1, &conditional_params),
               "cudaGraphAddNode(conditional)")) {
      goto cleanup;
    }
    cudaGraph_t body_graph = conditional_params.conditional.phGraph_out[0];
    if (body_graph == nullptr) {
      std::fprintf(stderr, "Conditional node did not expose its body graph.\n");
      goto cleanup;
    }

    cudaGraphNodeParams branch_params{};
    branch_params.type = cudaGraphNodeTypeKernel;
    branch_params.kernel.func = reinterpret_cast<void*>(selected_branch);
    branch_params.kernel.gridDim = dim3(1);
    branch_params.kernel.blockDim = dim3(1);
    void* branch_arguments[] = {&result};
    branch_params.kernel.kernelParams = branch_arguments;
    cudaGraphNode_t branch_node{};
    if (!check(cudaGraphAddNode(&branch_node, body_graph, nullptr, nullptr, 0,
                                &branch_params),
               "cudaGraphAddNode(conditional body kernel)") ||
        !check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
               "cudaGraphInstantiate")) {
      goto cleanup;
    }
  }

  {
    const int flags[] = {0, 1};
    const int expected[] = {0, 1};
    passed = true;
    for (int i = 0; i < 2; ++i) {
      int observed = -1;
      if (!check(cudaMemcpy(flag, &flags[i], sizeof(int), cudaMemcpyHostToDevice),
                 "cudaMemcpy(flag)") ||
          !check(cudaMemset(result, 0, sizeof(int)), "cudaMemset(result)") ||
          !check(cudaGraphLaunch(executable, nullptr), "cudaGraphLaunch") ||
          !check(cudaDeviceSynchronize(), "cudaDeviceSynchronize") ||
          !check(cudaMemcpy(&observed, result, sizeof(int), cudaMemcpyDeviceToHost),
                 "cudaMemcpy(result)")) {
        passed = false;
        break;
      }
      if (observed != expected[i]) {
        std::fprintf(stderr, "Flag %d selected result %d, expected %d.\n",
                     flags[i], observed, expected[i]);
        passed = false;
        break;
      }
    }
    if (passed) std::printf("Conditional IF graph selected the expected branch for both inputs.\n");
  }

cleanup:
  if (executable) check(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy");
  if (graph) check(cudaGraphDestroy(graph), "cudaGraphDestroy");
  if (flag) check(cudaFree(flag), "cudaFree(flag)");
  if (result) check(cudaFree(result), "cudaFree(result)");
  return passed ? 0 : 1;
}

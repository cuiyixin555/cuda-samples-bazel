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

#include "jacobiCudaGraphs.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  return false;
}

__global__ void jacobi_step(const float* current, float* next, int count) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < count) {
    const float left = row == 0 ? 0.0f : current[row - 1];
    const float right = row == count - 1 ? 0.0f : current[row + 1];
    next[row] = (1.0f + left + right) * 0.25f;
  }
}

void cpu_jacobi(std::vector<float>* values, int iterations) {
  std::vector<float> next(values->size(), 0.0f);
  for (int iteration = 0; iteration < iterations; ++iteration) {
    for (size_t row = 0; row < values->size(); ++row) {
      const float left = row == 0 ? 0.0f : (*values)[row - 1];
      const float right = row + 1 == values->size() ? 0.0f : (*values)[row + 1];
      next[row] = (1.0f + left + right) * 0.25f;
    }
    values->swap(next);
  }
}

bool build_jacobi_graph(cudaGraph_t* graph, cudaGraphNode_t* kernel_node,
                        float* input, float* output, int count) {
  if (!check(cudaGraphCreate(graph, 0), "cudaGraphCreate")) return false;
  void* arguments[] = {&input, &output, &count};
  cudaKernelNodeParams params{};
  params.func = reinterpret_cast<void*>(jacobi_step);
  params.gridDim = dim3((count + 255) / 256);
  params.blockDim = dim3(256);
  params.kernelParams = arguments;
  if (!check(cudaGraphAddKernelNode(kernel_node, *graph, nullptr, 0, &params),
             "cudaGraphAddKernelNode")) {
    cudaGraphDestroy(*graph);
    *graph = nullptr;
    return false;
  }
  return true;
}

bool run_set_params(float* first, float* second, int count, int iterations,
                    cudaStream_t stream, std::vector<float>* result) {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaGraphNode_t kernel_node{};
  if (!build_jacobi_graph(&graph, &kernel_node, first, second, count) ||
      !check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
             "cudaGraphInstantiate(set params)")) {
    if (graph) cudaGraphDestroy(graph);
    return false;
  }

  float* current = first;
  float* next = second;
  bool succeeded = true;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    int element_count = count;
    void* arguments[] = {&current, &next, &element_count};
    cudaKernelNodeParams params{};
    params.func = reinterpret_cast<void*>(jacobi_step);
    params.gridDim = dim3((count + 255) / 256);
    params.blockDim = dim3(256);
    params.kernelParams = arguments;
    if (!check(cudaGraphExecKernelNodeSetParams(executable, kernel_node, &params),
               "cudaGraphExecKernelNodeSetParams") ||
        !check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch(set params)") ||
        !check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(set params)")) {
      succeeded = false;
      break;
    }
    float* temporary = current;
    current = next;
    next = temporary;
  }
  if (succeeded) {
    succeeded = check(cudaMemcpy(result->data(), next, count * sizeof(float),
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy(set params result)");
  }
  if (executable) check(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy");
  if (graph) check(cudaGraphDestroy(graph), "cudaGraphDestroy");
  return succeeded;
}

bool run_exec_update(float* first, float* second, int count, int iterations,
                     cudaStream_t stream, std::vector<float>* result) {
  cudaGraphExec_t executable = nullptr;
  float* current = first;
  float* next = second;
  bool succeeded = true;

  for (int iteration = 0; iteration < iterations; ++iteration) {
    cudaGraph_t graph = nullptr;
    cudaGraphNode_t kernel_node{};
    if (!build_jacobi_graph(&graph, &kernel_node, current, next, count)) {
      succeeded = false;
      break;
    }
    if (executable == nullptr) {
      succeeded = check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr,
                                             0),
                        "cudaGraphInstantiate(update)");
    } else {
      cudaGraphExecUpdateResult update_result{};
      succeeded = check(cudaGraphExecUpdate(executable, graph, nullptr,
                                            &update_result),
                        "cudaGraphExecUpdate");
      if (succeeded && update_result != cudaGraphExecUpdateSuccess) {
        std::fprintf(stderr, "Graph executable update result %d is not success.\n",
                     static_cast<int>(update_result));
        succeeded = false;
      }
    }
    check(cudaGraphDestroy(graph), "cudaGraphDestroy(update source)");
    if (!succeeded ||
        !check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch(update)") ||
        !check(cudaStreamSynchronize(stream),
               "cudaStreamSynchronize(update)")) {
      succeeded = false;
      break;
    }
    float* temporary = current;
    current = next;
    next = temporary;
  }
  if (succeeded) {
    succeeded = check(cudaMemcpy(result->data(), next, count * sizeof(float),
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy(update result)");
  }
  if (executable) check(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy");
  return succeeded;
}

}  // namespace

int jacobi_cuda_graphs::run_demo() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    cudaGetLastError();
    return 77;
  }
  constexpr int kCount = 512;
  constexpr int kIterations = 100;
  constexpr size_t kBytes = kCount * sizeof(float);
  float* first = nullptr;
  float* second = nullptr;
  float* third = nullptr;
  float* fourth = nullptr;
  cudaStream_t stream = nullptr;
  bool passed = false;
  std::vector<float> set_params_result(kCount, 0.0f);
  std::vector<float> exec_update_result(kCount, 0.0f);
  std::vector<float> cpu_result(kCount, 0.0f);

  if (!check(cudaMalloc(&first, kBytes), "cudaMalloc(first)") ||
      !check(cudaMalloc(&second, kBytes), "cudaMalloc(second)") ||
      !check(cudaMalloc(&third, kBytes), "cudaMalloc(third)") ||
      !check(cudaMalloc(&fourth, kBytes), "cudaMalloc(fourth)") ||
      !check(cudaMemset(first, 0, kBytes), "cudaMemset(first)") ||
      !check(cudaMemset(second, 0, kBytes), "cudaMemset(second)") ||
      !check(cudaMemset(third, 0, kBytes), "cudaMemset(third)") ||
      !check(cudaMemset(fourth, 0, kBytes), "cudaMemset(fourth)") ||
      !check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags")) {
    goto cleanup;
  }

  if (!run_set_params(first, second, kCount, kIterations, stream,
                      &set_params_result) ||
      !run_exec_update(third, fourth, kCount, kIterations, stream,
                       &exec_update_result)) {
    goto cleanup;
  }
  cpu_jacobi(&cpu_result, kIterations);
  passed = true;
  for (int i = 0; i < kCount; ++i) {
    if (std::fabs(set_params_result[i] - cpu_result[i]) > 1.0e-6f ||
        std::fabs(exec_update_result[i] - cpu_result[i]) > 1.0e-6f) {
      std::fprintf(stderr,
                   "Jacobi mismatch at %d: set-params %.8g, exec-update %.8g, "
                   "CPU %.8g\n",
                   i, set_params_result[i], exec_update_result[i],
                   cpu_result[i]);
      passed = false;
      break;
    }
  }
  if (passed)
    std::printf("Jacobi graph kernel-parameter updates and executable graph "
                "updates both passed %d steps.\n",
                kIterations);

cleanup:
  if (stream) check(cudaStreamDestroy(stream), "cudaStreamDestroy");
  if (first) check(cudaFree(first), "cudaFree(first)");
  if (second) check(cudaFree(second), "cudaFree(second)");
  if (third) check(cudaFree(third), "cudaFree(third)");
  if (fourth) check(cudaFree(fourth), "cudaFree(fourth)");
  return passed ? 0 : 1;
}

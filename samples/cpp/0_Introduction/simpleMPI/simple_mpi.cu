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
#include "simple_mpi.h"
#include <cuda_runtime.h>
#include <iostream>

namespace {
bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}
__global__ void square_root(const float* input, float* output, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) output[i] = sqrtf(input[i]);
}
class Buffers {
 public:
  ~Buffers() { release(); }
  bool release() {
    bool ok = true;
    if (output) { ok = check(cudaFree(output), "cudaFree(output)") && ok; output = nullptr; }
    if (input) { ok = check(cudaFree(input), "cudaFree(input)") && ok; input = nullptr; }
    return ok;
  }
  float* input = nullptr;
  float* output = nullptr;
};
}  // namespace

namespace simple_mpi {
bool compute_gpu(float* data, int count, int local_rank) {
  int devices = 0;
  if (!check(cudaGetDeviceCount(&devices), "cudaGetDeviceCount")) return false;
  if (devices == 0) { std::cerr << "No CUDA devices available\n"; return false; }
  if (!check(cudaSetDevice(local_rank % devices), "cudaSetDevice")) return false;
  const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
  Buffers buffers;
  if (!check(cudaMalloc(&buffers.input, bytes), "cudaMalloc(input)") ||
      !check(cudaMalloc(&buffers.output, bytes), "cudaMalloc(output)") ||
      !check(cudaMemcpy(buffers.input, data, bytes, cudaMemcpyHostToDevice), "cudaMemcpy(input)"))
    return false;
  square_root<<<(count + 255) / 256, 256>>>(buffers.input, buffers.output, count);
  if (!check(cudaGetLastError(), "square_root") ||
      !check(cudaMemcpy(data, buffers.output, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(output)"))
    return false;
  return buffers.release();
}
}  // namespace simple_mpi

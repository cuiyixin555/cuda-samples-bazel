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

#include "volumeFiltering.h"

#include <cuda_runtime.h>

#include <cmath>
#include <vector>

namespace {
__host__ __device__ int clamp_coordinate(int coordinate, int extent) {
  return coordinate < 0 ? 0 : (coordinate >= extent ? extent - 1 : coordinate);
}

__host__ __device__ float box_filter_at(const float* input, int x, int y, int z,
                                        int dim) {
  float sum = 0.0f;
  for (int dz = -1; dz <= 1; ++dz) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        const int px = clamp_coordinate(x + dx, dim);
        const int py = clamp_coordinate(y + dy, dim);
        const int pz = clamp_coordinate(z + dz, dim);
        sum += input[pz * dim * dim + py * dim + px];
      }
    }
  }
  return sum / 27.0f;
}

__global__ void filter_kernel(const float* input, float* output, int dim) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = dim * dim * dim;
  if (index >= count) return;
  const int x = index % dim;
  const int y = (index / dim) % dim;
  const int z = index / (dim * dim);
  output[index] = box_filter_at(input, x, y, z, dim);
}
}  // namespace

namespace volume_filtering {
bool run_demo() {
  constexpr int dim = 10, count = dim * dim * dim;
  std::vector<float> input(count), reference(count), gpu(count);
  for (int z = 0; z < dim; ++z) {
    for (int y = 0; y < dim; ++y) {
      for (int x = 0; x < dim; ++x) {
        const int index = z * dim * dim + y * dim + x;
        input[index] = 0.5f + 0.25f * std::sin(0.7f * x) *
                                    std::cos(0.4f * y) +
                       0.02f * z;
      }
    }
  }
  for (int z = 0; z < dim; ++z) {
    for (int y = 0; y < dim; ++y) {
      for (int x = 0; x < dim; ++x) {
        reference[z * dim * dim + y * dim + x] =
            box_filter_at(input.data(), x, y, z, dim);
      }
    }
  }
  float *device_input = nullptr, *device_output = nullptr;
  const size_t bytes = count * sizeof(float);
  if (cudaMalloc(&device_input, bytes) != cudaSuccess ||
      cudaMalloc(&device_output, bytes) != cudaSuccess) {
    if (device_input) cudaFree(device_input);
    if (device_output) cudaFree(device_output);
    return false;
  }
  bool ok = cudaMemcpy(device_input, input.data(), bytes,
                       cudaMemcpyHostToDevice) == cudaSuccess;
  if (ok) {
    filter_kernel<<<(count + 127) / 128, 128>>>(device_input, device_output,
                                                dim);
    ok = cudaGetLastError() == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess &&
         cudaMemcpy(gpu.data(), device_output, bytes,
                    cudaMemcpyDeviceToHost) == cudaSuccess;
  }
  cudaFree(device_input);
  cudaFree(device_output);
  if (!ok) return false;
  for (int i = 0; i < count; ++i) {
    if (std::fabs(gpu[i] - reference[i]) > 1.0e-5f) return false;
  }
  return true;
}
}  // namespace volume_filtering

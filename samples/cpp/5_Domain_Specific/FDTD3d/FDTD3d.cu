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

#include "FDTD3d.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {
__global__ void advance_field(const float* input, float* output, int nx, int ny,
                              int nz) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = nx * ny * nz;
  if (index >= count) return;
  const int x = index % nx;
  const int y = (index / nx) % ny;
  const int z = index / (nx * ny);
  if (x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny ||
      z + 1 == nz) {
    output[index] = 0.0f;
    return;
  }
  const float laplacian =
      input[index - 1] + input[index + 1] + input[index - nx] +
      input[index + nx] + input[index - nx * ny] + input[index + nx * ny] -
      6.0f * input[index];
  output[index] = input[index] + 0.1f * laplacian;
}
}  // namespace

namespace fdtd3d {
bool run_demo() {
  constexpr int nx = 9, ny = 8, nz = 7, steps = 3;
  constexpr int count = nx * ny * nz;
  std::vector<float> initial(count), reference(count), gpu(count);
  for (int i = 0; i < count; ++i) {
    initial[i] = static_cast<float>((i * 17) % 101) / 101.0f;
  }
  std::vector<float> cpu_a = initial, cpu_b(count);
  for (int step = 0; step < steps; ++step) {
    for (int z = 0; z < nz; ++z) {
      for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
          const int i = z * nx * ny + y * nx + x;
          if (x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny ||
              z + 1 == nz) {
            cpu_b[i] = 0.0f;
          } else {
            const float laplacian =
                cpu_a[i - 1] + cpu_a[i + 1] + cpu_a[i - nx] +
                cpu_a[i + nx] + cpu_a[i - nx * ny] + cpu_a[i + nx * ny] -
                6.0f * cpu_a[i];
            cpu_b[i] = cpu_a[i] + 0.1f * laplacian;
          }
        }
      }
    }
    cpu_a.swap(cpu_b);
  }

  float *device_a = nullptr, *device_b = nullptr;
  if (cudaMalloc(&device_a, count * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&device_b, count * sizeof(float)) != cudaSuccess) {
    if (device_a) cudaFree(device_a);
    if (device_b) cudaFree(device_b);
    return false;
  }
  bool ok = cudaMemcpy(device_a, initial.data(), count * sizeof(float),
                       cudaMemcpyHostToDevice) == cudaSuccess;
  for (int step = 0; ok && step < steps; ++step) {
    advance_field<<<(count + 127) / 128, 128>>>(device_a, device_b, nx, ny, nz);
    ok = cudaGetLastError() == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess;
    std::swap(device_a, device_b);
  }
  ok = ok && cudaMemcpy(gpu.data(), device_a, count * sizeof(float),
                        cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(device_a);
  cudaFree(device_b);
  if (!ok) return false;
  reference = cpu_a;
  for (int i = 0; i < count; ++i) {
    if (std::fabs(gpu[i] - reference[i]) > 1.0e-5f) return false;
  }
  return true;
}
}  // namespace fdtd3d

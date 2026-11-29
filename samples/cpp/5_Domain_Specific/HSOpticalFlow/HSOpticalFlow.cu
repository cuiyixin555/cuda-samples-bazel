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

#include "HSOpticalFlow.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
struct Flow {
  float u;
  float v;
};

__host__ __device__ int clamp_index(int value, int upper) {
  return value < 0 ? 0 : (value >= upper ? upper - 1 : value);
}

__host__ __device__ Flow estimate_pixel(const float* first, const float* second,
                                        int x, int y, int width, int height) {
  float xx = 0.0f, xy = 0.0f, yy = 0.0f, xt = 0.0f, yt = 0.0f;
  for (int wy = -1; wy <= 1; ++wy) {
    for (int wx = -1; wx <= 1; ++wx) {
      const int px = clamp_index(x + wx, width);
      const int py = clamp_index(y + wy, height);
      const int left = py * width + clamp_index(px - 1, width);
      const int right = py * width + clamp_index(px + 1, width);
      const int up = clamp_index(py - 1, height) * width + px;
      const int down = clamp_index(py + 1, height) * width + px;
      const float ix = 0.25f * ((first[right] - first[left]) +
                                (second[right] - second[left]));
      const float iy = 0.25f * ((first[down] - first[up]) +
                                (second[down] - second[up]));
      const float it = second[py * width + px] - first[py * width + px];
      xx += ix * ix;
      xy += ix * iy;
      yy += iy * iy;
      xt += ix * it;
      yt += iy * it;
    }
  }
  const float determinant = xx * yy - xy * xy;
  if (determinant < 1.0e-8f) return {0.0f, 0.0f};
  return {(-yy * xt + xy * yt) / determinant,
          (xy * xt - xx * yt) / determinant};
}

__global__ void flow_kernel(const float* first, const float* second, float* u,
                            float* v, int width, int height) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= width * height) return;
  const int x = index % width;
  const int y = index / width;
  const Flow flow = estimate_pixel(first, second, x, y, width, height);
  u[index] = flow.u;
  v[index] = flow.v;
}

float synthetic_frame(float x, float y) {
  const float a = (x - 11.0f) * (x - 11.0f) + (y - 10.0f) * (y - 10.0f);
  const float b = 0.7f * ((x - 22.0f) * (x - 22.0f) +
                          (y - 17.0f) * (y - 17.0f));
  return std::exp(-a / 28.0f) + 0.6f * std::exp(-b / 20.0f);
}
}  // namespace

namespace hs_optical_flow {
bool run_demo() {
  constexpr int width = 32, height = 24;
  constexpr int count = width * height;
  std::vector<float> first(count), second(count), cpu_u(count), cpu_v(count);
  std::vector<float> gpu_u(count), gpu_v(count);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int i = y * width + x;
      first[i] = synthetic_frame(static_cast<float>(x), static_cast<float>(y));
      second[i] = synthetic_frame(static_cast<float>(x - 1),
                                  static_cast<float>(y + 1));
    }
  }
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int i = y * width + x;
      const Flow flow = estimate_pixel(first.data(), second.data(), x, y, width,
                                       height);
      cpu_u[i] = flow.u;
      cpu_v[i] = flow.v;
    }
  }
  float *d_first = nullptr, *d_second = nullptr, *d_u = nullptr, *d_v = nullptr;
  const size_t bytes = count * sizeof(float);
  if (cudaMalloc(&d_first, bytes) != cudaSuccess ||
      cudaMalloc(&d_second, bytes) != cudaSuccess ||
      cudaMalloc(&d_u, bytes) != cudaSuccess ||
      cudaMalloc(&d_v, bytes) != cudaSuccess) {
    if (d_first) cudaFree(d_first);
    if (d_second) cudaFree(d_second);
    if (d_u) cudaFree(d_u);
    if (d_v) cudaFree(d_v);
    return false;
  }
  bool ok = cudaMemcpy(d_first, first.data(), bytes, cudaMemcpyHostToDevice) ==
                cudaSuccess &&
            cudaMemcpy(d_second, second.data(), bytes, cudaMemcpyHostToDevice) ==
                cudaSuccess;
  if (ok) {
    flow_kernel<<<(count + 127) / 128, 128>>>(d_first, d_second, d_u, d_v,
                                               width, height);
    ok = cudaGetLastError() == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess &&
         cudaMemcpy(gpu_u.data(), d_u, bytes, cudaMemcpyDeviceToHost) ==
             cudaSuccess &&
         cudaMemcpy(gpu_v.data(), d_v, bytes, cudaMemcpyDeviceToHost) ==
             cudaSuccess;
  }
  cudaFree(d_first);
  cudaFree(d_second);
  cudaFree(d_u);
  cudaFree(d_v);
  if (!ok) return false;
  for (int i = 0; i < count; ++i) {
    if (std::fabs(gpu_u[i] - cpu_u[i]) > 5.0e-5f ||
        std::fabs(gpu_v[i] - cpu_v[i]) > 5.0e-5f) {
      std::cerr << "Flow mismatch at " << i << ": GPU (" << gpu_u[i] << ", "
                << gpu_v[i] << ") CPU (" << cpu_u[i] << ", " << cpu_v[i]
                << ")\n";
      return false;
    }
  }
  return true;
}
}  // namespace hs_optical_flow

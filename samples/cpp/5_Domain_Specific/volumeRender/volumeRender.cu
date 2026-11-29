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

#include "volumeRender.h"

#include <cuda_runtime.h>

#include <cmath>
#include <vector>

namespace {
__host__ __device__ float march_ray(const float* volume, int volume_dim, int x,
                                    int y, int image_width,
                                    int image_height) {
  const int vx = 1 + x * (volume_dim - 3) / image_width;
  const int vy = 1 + y * (volume_dim - 3) / image_height;
  float accumulated = 0.0f;
  float transmittance = 1.0f;
  for (int z = 0; z < volume_dim; ++z) {
    const float density = volume[z * volume_dim * volume_dim +
                                 vy * volume_dim + vx];
    const float alpha = 0.08f * density;
    accumulated += transmittance * alpha * density;
    transmittance *= 1.0f - alpha;
  }
  return accumulated;
}

__global__ void render_kernel(const float* volume, float* pixels, int dim,
                              int width, int height) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= width * height) return;
  pixels[index] = march_ray(volume, dim, index % width, index / width, width,
                            height);
}
}  // namespace

namespace volume_render {
bool run_demo() {
  constexpr int dim = 16, width = 13, height = 11;
  constexpr int volume_count = dim * dim * dim, pixel_count = width * height;
  std::vector<float> volume(volume_count), reference(pixel_count), gpu(pixel_count);
  for (int z = 0; z < dim; ++z) {
    for (int y = 0; y < dim; ++y) {
      for (int x = 0; x < dim; ++x) {
        const float fx = 2.0f * x / (dim - 1) - 1.0f;
        const float fy = 2.0f * y / (dim - 1) - 1.0f;
        const float fz = 2.0f * z / (dim - 1) - 1.0f;
        const float radius = std::sqrt(fx * fx + fy * fy + fz * fz);
        volume[z * dim * dim + y * dim + x] =
            radius < 0.95f ? (0.95f - radius) / 0.95f : 0.0f;
      }
    }
  }
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      reference[y * width + x] = march_ray(volume.data(), dim, x, y, width,
                                           height);
    }
  }
  float *device_volume = nullptr, *device_pixels = nullptr;
  const size_t volume_bytes = volume_count * sizeof(float);
  const size_t pixel_bytes = pixel_count * sizeof(float);
  if (cudaMalloc(&device_volume, volume_bytes) != cudaSuccess ||
      cudaMalloc(&device_pixels, pixel_bytes) != cudaSuccess) {
    if (device_volume) cudaFree(device_volume);
    if (device_pixels) cudaFree(device_pixels);
    return false;
  }
  bool ok = cudaMemcpy(device_volume, volume.data(), volume_bytes,
                       cudaMemcpyHostToDevice) == cudaSuccess;
  if (ok) {
    render_kernel<<<(pixel_count + 127) / 128, 128>>>(
        device_volume, device_pixels, dim, width, height);
    ok = cudaGetLastError() == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess &&
         cudaMemcpy(gpu.data(), device_pixels, pixel_bytes,
                    cudaMemcpyDeviceToHost) == cudaSuccess;
  }
  cudaFree(device_volume);
  cudaFree(device_pixels);
  if (!ok) return false;
  for (int i = 0; i < pixel_count; ++i) {
    if (std::fabs(gpu[i] - reference[i]) > 1.0e-5f) return false;
  }
  return true;
}
}  // namespace volume_render

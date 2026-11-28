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

#include "simple_surface_write.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

constexpr int kWidth = 128;
constexpr int kHeight = 128;
constexpr std::size_t kBytes = kWidth * kHeight * sizeof(float);

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

class Resources {
 public:
  ~Resources() { release(); }

  bool release() {
    bool ok = true;
    if (pending) {
      ok = check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize") && ok;
      pending = false;
    }
    if (texture != 0) {
      ok = check_cuda(cudaDestroyTextureObject(texture),
                      "cudaDestroyTextureObject") && ok;
      texture = 0;
    }
    if (surface != 0) {
      ok = check_cuda(cudaDestroySurfaceObject(surface),
                      "cudaDestroySurfaceObject") && ok;
      surface = 0;
    }
    if (array != nullptr) {
      ok = check_cuda(cudaFreeArray(array), "cudaFreeArray") && ok;
      array = nullptr;
    }
    if (output != nullptr) {
      ok = check_cuda(cudaFree(output), "cudaFree(output)") && ok;
      output = nullptr;
    }
    if (input != nullptr) {
      ok = check_cuda(cudaFree(input), "cudaFree(input)") && ok;
      input = nullptr;
    }
    return ok;
  }

  float* input = nullptr;
  float* output = nullptr;
  cudaArray_t array = nullptr;
  cudaSurfaceObject_t surface = 0;
  cudaTextureObject_t texture = 0;
  bool pending = false;
};

__global__ void write_surface(const float* input, cudaSurfaceObject_t surface) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < kWidth && y < kHeight) {
    surf2Dwrite(input[y * kWidth + x], surface, x * sizeof(float), y);
  }
}

__global__ void rotate(cudaTextureObject_t texture, float* output, float angle) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < kWidth && y < kHeight) {
    const float u = static_cast<float>(x) / kWidth - 0.5f;
    const float v = static_cast<float>(y) / kHeight - 0.5f;
    const float rotated_u = u * cosf(angle) - v * sinf(angle) + 0.5f;
    const float rotated_v = v * cosf(angle) + u * sinf(angle) + 0.5f;
    output[y * kWidth + x] = tex2D<float>(texture, rotated_u, rotated_v);
  }
}

int wrap(int x, int size) {
  const int value = x % size;
  return value < 0 ? value + size : value;
}

float reference(const std::vector<float>& input, int x, int y, float angle) {
  const float u = static_cast<float>(x) / kWidth - 0.5f;
  const float v = static_cast<float>(y) / kHeight - 0.5f;
  const float tx = (u * std::cos(angle) - v * std::sin(angle) + 0.5f) * kWidth - 0.5f;
  const float ty = (v * std::cos(angle) + u * std::sin(angle) + 0.5f) * kHeight - 0.5f;
  const int x0 = static_cast<int>(std::floor(tx));
  const int y0 = static_cast<int>(std::floor(ty));
  const float fx = tx - x0;
  const float fy = ty - y0;
  const float a = input[wrap(y0, kHeight) * kWidth + wrap(x0, kWidth)];
  const float b = input[wrap(y0, kHeight) * kWidth + wrap(x0 + 1, kWidth)];
  const float c = input[wrap(y0 + 1, kHeight) * kWidth + wrap(x0, kWidth)];
  const float d = input[wrap(y0 + 1, kHeight) * kWidth + wrap(x0 + 1, kWidth)];
  return (1.0f - fy) * ((1.0f - fx) * a + fx * b) +
         fy * ((1.0f - fx) * c + fx * d);
}

}  // namespace

namespace simple_surface_write {

int run_demo() {
  std::vector<float> input(kWidth * kHeight);
  std::vector<float> output(input.size());
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) {
      input[y * kWidth + x] = static_cast<float>((x % 32) + (y % 32)) / 64.0f;
    }
  }

  Resources resources;
  const cudaChannelFormatDesc channel = cudaCreateChannelDesc<float>();
  if (!check_cuda(cudaMalloc(&resources.input, kBytes), "cudaMalloc(input)") ||
      !check_cuda(cudaMalloc(&resources.output, kBytes), "cudaMalloc(output)") ||
      !check_cuda(cudaMallocArray(&resources.array, &channel, kWidth, kHeight,
                                 cudaArraySurfaceLoadStore), "cudaMallocArray") ||
      !check_cuda(cudaMemcpy(resources.input, input.data(), kBytes,
                             cudaMemcpyHostToDevice), "cudaMemcpy(input)")) {
    return EXIT_FAILURE;
  }
  cudaResourceDesc resource_desc{};
  resource_desc.resType = cudaResourceTypeArray;
  resource_desc.res.array.array = resources.array;
  cudaTextureDesc texture_desc{};
  texture_desc.normalizedCoords = 1;
  texture_desc.filterMode = cudaFilterModeLinear;
  texture_desc.addressMode[0] = cudaAddressModeWrap;
  texture_desc.addressMode[1] = cudaAddressModeWrap;
  texture_desc.readMode = cudaReadModeElementType;
  if (!check_cuda(cudaCreateSurfaceObject(&resources.surface, &resource_desc),
                  "cudaCreateSurfaceObject") ||
      !check_cuda(cudaCreateTextureObject(&resources.texture, &resource_desc,
                                         &texture_desc, nullptr),
                  "cudaCreateTextureObject")) {
    return EXIT_FAILURE;
  }
  const dim3 threads(8, 8);
  const dim3 blocks((kWidth + threads.x - 1) / threads.x,
                    (kHeight + threads.y - 1) / threads.y);
  write_surface<<<blocks, threads>>>(resources.input, resources.surface);
  resources.pending = true;
  bool ok = check_cuda(cudaGetLastError(), "write_surface");
  for (const float angle : {0.0f, 0.5f}) {
    if (!ok) {
      break;
    }
    rotate<<<blocks, threads>>>(resources.texture, resources.output, angle);
    ok = check_cuda(cudaGetLastError(), "rotate") &&
         check_cuda(cudaMemcpy(output.data(), resources.output, kBytes,
                               cudaMemcpyDeviceToHost), "cudaMemcpy(output)");
    for (int y = 0; ok && y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const float expected = reference(input, x, y, angle);
        const float actual = output[y * kWidth + x];
        if (!std::isfinite(actual) || std::fabs(actual - expected) > 0.005f) {
          std::cerr << "Mismatch at (" << x << ", " << y << "), angle "
                    << angle << ": " << actual << ", expected " << expected
                    << '\n';
          ok = false;
          break;
        }
      }
    }
  }
  ok = resources.release() && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_surface_write

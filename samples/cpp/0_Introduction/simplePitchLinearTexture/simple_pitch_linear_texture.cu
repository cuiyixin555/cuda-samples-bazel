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

#include "simple_pitch_linear_texture.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

constexpr int kWidth = 513;
constexpr int kHeight = 257;
constexpr int kShiftX = 5;
constexpr int kShiftY = 7;
constexpr std::size_t kRowBytes = kWidth * sizeof(float);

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
    if (array_texture != 0) {
      ok = check_cuda(cudaDestroyTextureObject(array_texture),
                      "cudaDestroyTextureObject(array)") && ok;
      array_texture = 0;
    }
    if (pitch_texture != 0) {
      ok = check_cuda(cudaDestroyTextureObject(pitch_texture),
                      "cudaDestroyTextureObject(pitch)") && ok;
      pitch_texture = 0;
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
  std::size_t input_pitch = 0;
  std::size_t output_pitch = 0;
  cudaArray_t array = nullptr;
  cudaTextureObject_t pitch_texture = 0;
  cudaTextureObject_t array_texture = 0;
  bool pending = false;
};

__global__ void shift(cudaTextureObject_t texture, float* output,
                      std::size_t pitch) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < kWidth && y < kHeight) {
    const float u = (x + kShiftX + 0.5f) / kWidth;
    const float v = (y + kShiftY + 0.5f) / kHeight;
    float* row = reinterpret_cast<float*>(
        reinterpret_cast<char*>(output) + y * pitch);
    row[x] = tex2D<float>(texture, u, v);
  }
}

bool check_result(const std::vector<float>& input,
                  const std::vector<float>& output, const char* name) {
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) {
      const float expected =
          input[((y + kShiftY) % kHeight) * kWidth + (x + kShiftX) % kWidth];
      const float actual = output[y * kWidth + x];
      if (actual != expected) {
        std::cerr << name << " mismatch at (" << x << ", " << y << "): "
                  << actual << ", expected " << expected << '\n';
        return false;
      }
    }
  }
  return true;
}

}  // namespace

namespace simple_pitch_linear_texture {

int run_demo() {
  std::vector<float> input(kWidth * kHeight);
  std::vector<float> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(i);
  }
  Resources resources;
  const cudaChannelFormatDesc channel = cudaCreateChannelDesc<float>();
  if (!check_cuda(cudaMallocPitch(&resources.input, &resources.input_pitch,
                                  kRowBytes, kHeight), "cudaMallocPitch(input)") ||
      !check_cuda(cudaMallocPitch(&resources.output, &resources.output_pitch,
                                  kRowBytes, kHeight), "cudaMallocPitch(output)") ||
      !check_cuda(cudaMallocArray(&resources.array, &channel, kWidth, kHeight),
                  "cudaMallocArray") ||
      !check_cuda(cudaMemcpy2D(resources.input, resources.input_pitch,
                               input.data(), kRowBytes, kRowBytes, kHeight,
                               cudaMemcpyHostToDevice), "cudaMemcpy2D(input)") ||
      !check_cuda(cudaMemcpy2DToArray(resources.array, 0, 0, input.data(),
                                     kRowBytes, kRowBytes, kHeight,
                                     cudaMemcpyHostToDevice),
                  "cudaMemcpy2DToArray")) {
    return EXIT_FAILURE;
  }

  cudaTextureDesc texture_desc{};
  texture_desc.normalizedCoords = 1;
  texture_desc.filterMode = cudaFilterModePoint;
  texture_desc.addressMode[0] = cudaAddressModeWrap;
  texture_desc.addressMode[1] = cudaAddressModeWrap;
  texture_desc.readMode = cudaReadModeElementType;
  cudaResourceDesc resource_desc{};
  resource_desc.resType = cudaResourceTypePitch2D;
  resource_desc.res.pitch2D.devPtr = resources.input;
  resource_desc.res.pitch2D.desc = channel;
  resource_desc.res.pitch2D.width = kWidth;
  resource_desc.res.pitch2D.height = kHeight;
  resource_desc.res.pitch2D.pitchInBytes = resources.input_pitch;
  if (!check_cuda(cudaCreateTextureObject(&resources.pitch_texture,
                                         &resource_desc, &texture_desc, nullptr),
                  "cudaCreateTextureObject(pitch)")) {
    return EXIT_FAILURE;
  }
  resource_desc = {};
  resource_desc.resType = cudaResourceTypeArray;
  resource_desc.res.array.array = resources.array;
  if (!check_cuda(cudaCreateTextureObject(&resources.array_texture,
                                         &resource_desc, &texture_desc, nullptr),
                  "cudaCreateTextureObject(array)")) {
    return EXIT_FAILURE;
  }

  const dim3 threads(16, 16);
  const dim3 blocks((kWidth + threads.x - 1) / threads.x,
                    (kHeight + threads.y - 1) / threads.y);
  bool ok = true;
  for (const auto texture : {resources.pitch_texture, resources.array_texture}) {
    shift<<<blocks, threads>>>(texture, resources.output, resources.output_pitch);
    resources.pending = true;
    if (!check_cuda(cudaGetLastError(), "shift") ||
        !check_cuda(cudaMemcpy2D(output.data(), kRowBytes, resources.output,
                                 resources.output_pitch, kRowBytes, kHeight,
                                 cudaMemcpyDeviceToHost), "cudaMemcpy2D(output)") ||
        !check_result(input, output,
                      texture == resources.pitch_texture ? "Pitch" : "Array")) {
      ok = false;
      break;
    }
  }
  ok = resources.release() && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_pitch_linear_texture

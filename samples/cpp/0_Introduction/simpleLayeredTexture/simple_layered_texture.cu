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

#include "simple_layered_texture.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

constexpr int kWidth = 512;
constexpr int kHeight = 512;
constexpr int kLayers = 5;
constexpr int kPlane = kWidth * kHeight;
constexpr std::size_t kBytes = kPlane * kLayers * sizeof(float);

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
    if (texture != 0) {
      ok = check_cuda(cudaDestroyTextureObject(texture),
                      "cudaDestroyTextureObject") && ok;
      texture = 0;
    }
    if (output != nullptr) {
      ok = check_cuda(cudaFree(output), "cudaFree(output)") && ok;
      output = nullptr;
    }
    if (array != nullptr) {
      ok = check_cuda(cudaFreeArray(array), "cudaFreeArray") && ok;
      array = nullptr;
    }
    return ok;
  }

  cudaArray_t array = nullptr;
  cudaTextureObject_t texture = 0;
  float* output = nullptr;
};

__global__ void transform(cudaTextureObject_t texture, float* output,
                          int layer) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < kWidth && y < kHeight) {
    const float u = (x + 0.5f) / kWidth;
    const float v = (y + 0.5f) / kHeight;
    output[layer * kPlane + y * kWidth + x] =
        -tex2DLayered<float>(texture, u, v, layer) + layer;
  }
}

}  // namespace

namespace simple_layered_texture {

int run_demo() {
  std::vector<float> input(kPlane * kLayers);
  std::vector<float> output(input.size());
  for (int layer = 0; layer < kLayers; ++layer) {
    for (int i = 0; i < kPlane; ++i) {
      input[layer * kPlane + i] = static_cast<float>((i % 1000) + 1000 * layer);
    }
  }

  Resources resources;
  const cudaChannelFormatDesc channel = cudaCreateChannelDesc<float>();
  const cudaExtent extent = make_cudaExtent(kWidth, kHeight, kLayers);
  if (!check_cuda(cudaMalloc(&resources.output, kBytes), "cudaMalloc(output)") ||
      !check_cuda(cudaMalloc3DArray(&resources.array, &channel, extent,
                                   cudaArrayLayered), "cudaMalloc3DArray")) {
    return EXIT_FAILURE;
  }

  cudaMemcpy3DParms copy{};
  copy.srcPtr = make_cudaPitchedPtr(input.data(), kWidth * sizeof(float),
                                    kWidth, kHeight);
  copy.dstArray = resources.array;
  copy.extent = extent;
  copy.kind = cudaMemcpyHostToDevice;
  cudaResourceDesc resource_desc{};
  resource_desc.resType = cudaResourceTypeArray;
  resource_desc.res.array.array = resources.array;
  cudaTextureDesc texture_desc{};
  texture_desc.normalizedCoords = 1;
  texture_desc.filterMode = cudaFilterModeLinear;
  texture_desc.addressMode[0] = cudaAddressModeWrap;
  texture_desc.addressMode[1] = cudaAddressModeWrap;
  texture_desc.readMode = cudaReadModeElementType;
  if (!check_cuda(cudaMemcpy3D(&copy), "cudaMemcpy3D") ||
      !check_cuda(cudaCreateTextureObject(&resources.texture, &resource_desc,
                                         &texture_desc, nullptr),
                  "cudaCreateTextureObject")) {
    return EXIT_FAILURE;
  }

  const dim3 threads(8, 8);
  const dim3 blocks((kWidth + threads.x - 1) / threads.x,
                    (kHeight + threads.y - 1) / threads.y);
  bool ok = true;
  for (int layer = 0; layer < kLayers; ++layer) {
    transform<<<blocks, threads>>>(resources.texture, resources.output, layer);
    if (!check_cuda(cudaGetLastError(), "transform")) {
      ok = false;
      break;
    }
  }
  if (ok) {
    ok = check_cuda(cudaMemcpy(output.data(), resources.output, kBytes,
                               cudaMemcpyDeviceToHost), "cudaMemcpy(output)");
  }
  if (ok) {
    for (int layer = 0; layer < kLayers && ok; ++layer) {
      for (int i = 0; i < kPlane; ++i) {
        const int index = layer * kPlane + i;
        const float expected = -input[index] + layer;
        if (!std::isfinite(output[index]) ||
            std::fabs(output[index] - expected) > 0.005f) {
          std::cerr << "Mismatch at layer " << layer << ", index " << i
                    << ": " << output[index] << ", expected " << expected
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

}  // namespace simple_layered_texture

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

#include "simple_cubemap_texture.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

constexpr int kWidth = 64;
constexpr int kFaces = 6;
constexpr int kPlane = kWidth * kWidth;
constexpr std::size_t kBytes = kPlane * kFaces * sizeof(float);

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
  bool pending = false;
};

__global__ void transform(cudaTextureObject_t texture, float* output) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= kWidth || y >= kWidth) {
    return;
  }
  const float u = 2.0f * (x + 0.5f) / kWidth - 1.0f;
  const float v = 2.0f * (y + 0.5f) / kWidth - 1.0f;
  const float3 directions[kFaces] = {
      {1.0f, -v, -u}, {-1.0f, -v, u}, {u, 1.0f, v},
      {u, -1.0f, -v}, {u, -v, 1.0f}, {-u, -v, -1.0f}};
  for (int face = 0; face < kFaces; ++face) {
    const float3 d = directions[face];
    output[face * kPlane + y * kWidth + x] =
        -texCubemap<float>(texture, d.x, d.y, d.z);
  }
}

}  // namespace

namespace simple_cubemap_texture {

int run_demo() {
  std::vector<float> input(kPlane * kFaces);
  std::vector<float> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(i);
  }

  Resources resources;
  const cudaChannelFormatDesc channel = cudaCreateChannelDesc<float>();
  const cudaExtent extent = make_cudaExtent(kWidth, kWidth, kFaces);
  if (!check_cuda(cudaMalloc(&resources.output, kBytes), "cudaMalloc(output)") ||
      !check_cuda(cudaMalloc3DArray(&resources.array, &channel, extent,
                                   cudaArrayCubemap), "cudaMalloc3DArray")) {
    return EXIT_FAILURE;
  }
  cudaMemcpy3DParms copy{};
  copy.srcPtr = make_cudaPitchedPtr(input.data(), kWidth * sizeof(float),
                                    kWidth, kWidth);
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
  texture_desc.addressMode[2] = cudaAddressModeWrap;
  texture_desc.readMode = cudaReadModeElementType;
  if (!check_cuda(cudaMemcpy3D(&copy), "cudaMemcpy3D") ||
      !check_cuda(cudaCreateTextureObject(&resources.texture, &resource_desc,
                                         &texture_desc, nullptr),
                  "cudaCreateTextureObject")) {
    return EXIT_FAILURE;
  }

  const dim3 threads(8, 8);
  const dim3 blocks((kWidth + threads.x - 1) / threads.x,
                    (kWidth + threads.y - 1) / threads.y);
  transform<<<blocks, threads>>>(resources.texture, resources.output);
  resources.pending = true;
  bool ok = check_cuda(cudaGetLastError(), "transform") &&
            check_cuda(cudaMemcpy(output.data(), resources.output, kBytes,
                                  cudaMemcpyDeviceToHost), "cudaMemcpy(output)");
  if (ok) {
    for (std::size_t i = 0; i < output.size(); ++i) {
      if (!std::isfinite(output[i]) || std::fabs(output[i] + input[i]) > 0.005f) {
        std::cerr << "Mismatch at face " << i / kPlane << ", pixel "
                  << i % kPlane << ": " << output[i]
                  << ", expected " << -input[i] << '\n';
        ok = false;
        break;
      }
    }
  }
  ok = resources.release() && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_cubemap_texture

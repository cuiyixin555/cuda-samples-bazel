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

#include "simple_texture.h"
#include "texture_image.h"

#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <new>
#include <vector>

namespace {
using namespace texture_image;

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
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
      ok = check_cuda(cudaDestroyTextureObject(texture), "cudaDestroyTextureObject") && ok;
      texture = 0;
    }
    if (array != nullptr) {
      ok = check_cuda(cudaFreeArray(array), "cudaFreeArray") && ok;
      array = nullptr;
    }
    if (output != nullptr) {
      ok = check_cuda(cudaFree(output), "cudaFree(output)") && ok;
      output = nullptr;
    }
    return ok;
  }

  cudaArray_t array = nullptr;
  cudaTextureObject_t texture = 0;
  float* output = nullptr;
  bool pending = false;
};

__global__ void transform(float* output, int width, int height,
                          cudaTextureObject_t texture) {
  const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= static_cast<unsigned int>(width) || y >= static_cast<unsigned int>(height)) return;
  const float u = static_cast<float>(x) - static_cast<float>(width) / 2.0f;
  const float v = static_cast<float>(y) - static_cast<float>(height) / 2.0f;
  const float tu = (u * cosf(kAngle) - v * sinf(kAngle)) / width + 0.5f;
  const float tv = (v * cosf(kAngle) + u * sinf(kAngle)) / height + 0.5f;
  output[static_cast<std::size_t>(y) * width + x] = tex2D<float>(texture, tu, tv);
}

}  // namespace

namespace simple_texture {

bool run_demo(const char* input_path, const char* reference_path, const char* output_path) {
  try {
    if (input_path == nullptr || reference_path == nullptr || output_path == nullptr ||
        *input_path == '\0' || *reference_path == '\0' || *output_path == '\0') {
      std::cerr << "Input, reference and output paths are required\n";
      return false;
    }
    Image input;
    Image expected;
    if (!load_pgm(input_path, input) || !load_pgm(reference_path, expected)) return false;
    if (input.width != expected.width || input.height != expected.height) {
      std::cerr << "Input and reference dimensions differ\n";
      return false;
    }
    if (!check_output_path(output_path, input_path, reference_path)) return false;
    const std::size_t size = input.pixels.size();
    if (size > std::vector<float>().max_size()) {
      std::cerr << "Image is too large\n";
      return false;
    }
    std::vector<float> pixels(size), output(size);
    for (std::size_t i = 0; i < size; ++i) pixels[i] = input.pixels[i] / 255.0f;
    Resources resources;
    const cudaChannelFormatDesc channel = cudaCreateChannelDesc<float>();
    if (!check_cuda(cudaMalloc(&resources.output, size * sizeof(float)), "cudaMalloc") ||
        !check_cuda(cudaMallocArray(&resources.array, &channel, input.width, input.height),
                    "cudaMallocArray") ||
        !check_cuda(cudaMemcpy2DToArray(resources.array, 0, 0, pixels.data(),
                                       input.width * sizeof(float),
                                       input.width * sizeof(float), input.height,
                                       cudaMemcpyHostToDevice), "cudaMemcpy2DToArray")) {
      return false;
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
    if (!check_cuda(cudaCreateTextureObject(&resources.texture, &resource_desc, &texture_desc,
                                           nullptr), "cudaCreateTextureObject")) return false;
    const dim3 threads(8, 8);
    const dim3 blocks((static_cast<unsigned int>(input.width) + 7) / 8,
                      (static_cast<unsigned int>(input.height) + 7) / 8);
    transform<<<blocks, threads>>>(resources.output, input.width, input.height, resources.texture);
    resources.pending = true;
    if (!check_cuda(cudaGetLastError(), "transform") ||
        !check_cuda(cudaMemcpy(output.data(), resources.output, size * sizeof(float),
                               cudaMemcpyDeviceToHost), "cudaMemcpy(output)")) return false;
    resources.pending = false;
    const bool reference_ok = verify_and_save(input, expected, output, output_path);
    return resources.release() && reference_ok;
  } catch (const std::bad_alloc&) {
    std::cerr << "Image memory allocation failed\n";
    return false;
  }
}

}  // namespace simple_texture

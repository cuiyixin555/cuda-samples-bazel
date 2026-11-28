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
#ifdef SIMPLE_TEXTURE_DRV_KERNEL
#include <cuda.h>
#include <cstddef>
extern "C" __global__ void transformKernel(float* output, int width, int height,
                                            float angle, CUtexObject texture) {
  const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= static_cast<unsigned int>(width) || y >= static_cast<unsigned int>(height)) return;
  const float u = static_cast<float>(x) - width / 2.0f;
  const float v = static_cast<float>(y) - height / 2.0f;
  const float tu = (u * cosf(angle) - v * sinf(angle)) / width + 0.5f;
  const float tv = (v * cosf(angle) + u * sinf(angle)) / height + 0.5f;
  output[static_cast<std::size_t>(y) * width + x] = tex2D<float>(texture, tu, tv);
}
#else
#include "simple_texture_drv.h"
#include "../simpleTexture/texture_image.h"
#include <cuda.h>
#include <iostream>
#include <new>
#include <vector>

namespace {
bool check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return true;
  const char* message = nullptr;
  if (cuGetErrorString(status, &message) == CUDA_SUCCESS && message)
    std::cerr << operation << " failed: " << message << '\n';
  else std::cerr << operation << " failed with CUDA error " << status << '\n';
  return false;
}
class Resources {
 public:
  ~Resources() { release(); }
  bool release() {
    bool ok = true;
    if (texture) { ok = check(cuTexObjectDestroy(texture), "cuTexObjectDestroy") && ok; texture = 0; }
    if (array) { ok = check(cuArrayDestroy(array), "cuArrayDestroy") && ok; array = nullptr; }
    if (output) { ok = check(cuMemFree(output), "cuMemFree") && ok; output = 0; }
    if (module) { ok = check(cuModuleUnload(module), "cuModuleUnload") && ok; module = nullptr; }
    if (context) { ok = check(cuCtxDestroy(context), "cuCtxDestroy") && ok; context = nullptr; }
    return ok;
  }
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUarray array = nullptr;
  CUtexObject texture = 0;
  CUdeviceptr output = 0;
};
}  // namespace
namespace simple_texture_drv {
bool run_demo(const char* module_path, const char* input_path,
              const char* reference_path, const char* output_path) {
  if (!module_path || !*module_path || !input_path || !*input_path ||
      !reference_path || !*reference_path || !output_path || !*output_path) {
    std::cerr << "Module, input, reference and output paths are required\n"; return false;
  }
  try {
    texture_image::Image input, expected;
    if (!texture_image::load_pgm(input_path, input) ||
        !texture_image::load_pgm(reference_path, expected)) return false;
    if (input.width != expected.width || input.height != expected.height) {
      std::cerr << "Input and reference dimensions differ\n"; return false;
    }
    if (!texture_image::check_output_path(output_path, input_path, reference_path)) return false;
    const std::size_t size = input.pixels.size();
    if (size > std::vector<float>().max_size()) { std::cerr << "Image is too large\n"; return false; }
    std::vector<float> pixels(size), output(size);
    for (std::size_t i = 0; i < size; ++i) pixels[i] = input.pixels[i] / 255.0f;
    Resources r;
    CUdevice device;
    if (!check(cuInit(0), "cuInit") || !check(cuDeviceGet(&device, 0), "cuDeviceGet")) return false;
#if CUDA_VERSION >= 13000
    if (!check(cuCtxCreate(&r.context, nullptr, 0, device), "cuCtxCreate")) return false;
#else
    if (!check(cuCtxCreate(&r.context, 0, device), "cuCtxCreate")) return false;
#endif
    CUfunction kernel;
    CUDA_ARRAY_DESCRIPTOR desc{};
    desc.Width = input.width;
    desc.Height = input.height;
    desc.Format = CU_AD_FORMAT_FLOAT;
    desc.NumChannels = 1;
    if (!check(cuModuleLoad(&r.module, module_path), "cuModuleLoad") ||
        !check(cuModuleGetFunction(&kernel, r.module, "transformKernel"), "cuModuleGetFunction") ||
        !check(cuMemAlloc(&r.output, size * sizeof(float)), "cuMemAlloc") ||
        !check(cuArrayCreate(&r.array, &desc), "cuArrayCreate")) return false;
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcHost = pixels.data();
    copy.srcPitch = input.width * sizeof(float);
    copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.dstArray = r.array;
    copy.WidthInBytes = copy.srcPitch;
    copy.Height = input.height;
    CUDA_RESOURCE_DESC resource{};
    resource.resType = CU_RESOURCE_TYPE_ARRAY;
    resource.res.array.hArray = r.array;
    CUDA_TEXTURE_DESC tex{};
    tex.addressMode[0] = CU_TR_ADDRESS_MODE_WRAP;
    tex.addressMode[1] = CU_TR_ADDRESS_MODE_WRAP;
    tex.filterMode = CU_TR_FILTER_MODE_LINEAR;
    tex.flags = CU_TRSF_NORMALIZED_COORDINATES;
    if (!check(cuMemcpy2D(&copy), "cuMemcpy2D") ||
        !check(cuTexObjectCreate(&r.texture, &resource, &tex, nullptr), "cuTexObjectCreate"))
      return false;
    int width = input.width, height = input.height;
    float angle = texture_image::kAngle;
    void* args[] = {&r.output, &width, &height, &angle, &r.texture};
    if (!check(cuLaunchKernel(kernel, (static_cast<unsigned int>(width) + 7) / 8,
                              (static_cast<unsigned int>(height) + 7) / 8, 1, 8, 8, 1,
                              0, nullptr, args, nullptr), "cuLaunchKernel") ||
        !check(cuMemcpyDtoH(output.data(), r.output, size * sizeof(float)), "cuMemcpyDtoH"))
      return false;
    const bool correct = texture_image::verify_and_save(input, expected, output, output_path);
    return r.release() && correct;
  } catch (const std::bad_alloc&) {
    std::cerr << "Image memory allocation failed\n"; return false;
  }
}
}  // namespace simple_texture_drv
#endif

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
#include "simple_texture3d.h"
#include "../simpleCUDA2GL/glx_window.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

namespace {
constexpr int kVolume = 32, kWidth = 512, kHeight = 512;
constexpr std::size_t kVolumeBytes = kVolume * kVolume * kVolume;
constexpr std::size_t kOutputBytes = kWidth * kHeight * sizeof(unsigned int);
__global__ void render(unsigned int* output, float z, cudaTextureObject_t texture) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < kWidth && y < kHeight) {
    const float voxel = tex3D<float>(texture, static_cast<float>(x) / kWidth,
                                     static_cast<float>(y) / kHeight, z);
    output[y * kWidth + x] = static_cast<unsigned int>(voxel * 255.0f);
  }
}
class Volume {
 public:
  ~Volume() { release(); }
  bool initialize(const std::vector<unsigned char>& data) {
    const cudaExtent extent = make_cudaExtent(kVolume, kVolume, kVolume);
    const cudaChannelFormatDesc channel = cudaCreateChannelDesc<unsigned char>();
    if (!glx_window::cuda_check(cudaMalloc3DArray(&array, &channel, extent), "cudaMalloc3DArray")) return false;
    cudaMemcpy3DParms copy{};
    copy.srcPtr = make_cudaPitchedPtr(const_cast<unsigned char*>(data.data()), kVolume, kVolume, kVolume);
    copy.dstArray = array;
    copy.extent = extent;
    copy.kind = cudaMemcpyHostToDevice;
    return glx_window::cuda_check(cudaMemcpy3D(&copy), "cudaMemcpy3D") && filter(true);
  }
  bool filter(bool linear) {
    if (texture) {
      if (!glx_window::cuda_check(cudaDestroyTextureObject(texture), "cudaDestroyTextureObject")) return false;
      texture = 0;
    }
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array;
    cudaTextureDesc desc{};
    desc.normalizedCoords = 1;
    desc.filterMode = linear ? cudaFilterModeLinear : cudaFilterModePoint;
    desc.addressMode[0] = cudaAddressModeWrap;
    desc.addressMode[1] = cudaAddressModeWrap;
    desc.addressMode[2] = cudaAddressModeWrap;
    desc.readMode = cudaReadModeNormalizedFloat;
    return glx_window::cuda_check(cudaCreateTextureObject(&texture, &resource, &desc, nullptr),
                                  "cudaCreateTextureObject");
  }
  bool release() {
    bool ok = true;
    if (texture) {
      ok = glx_window::cuda_check(cudaDestroyTextureObject(texture), "cudaDestroyTextureObject") && ok;
      texture = 0;
    }
    if (array) { ok = glx_window::cuda_check(cudaFreeArray(array), "cudaFreeArray") && ok; array = nullptr; }
    return ok;
  }
  cudaArray_t array = nullptr;
  cudaTextureObject_t texture = 0;
};
int wrap(int x) { x %= kVolume; return x < 0 ? x + kVolume : x; }
float reference(const std::vector<unsigned char>& data, int x, int y, float z, bool linear) {
  const float px = static_cast<float>(x) * kVolume / kWidth;
  const float py = static_cast<float>(y) * kVolume / kHeight;
  const float pz = z * kVolume;
  const auto voxel = [&](int a, int b, int c) {
    return static_cast<float>(data[(wrap(c) * kVolume + wrap(b)) * kVolume + wrap(a)]);
  };
  if (!linear) return voxel(static_cast<int>(std::floor(px)), static_cast<int>(std::floor(py)),
                            static_cast<int>(std::floor(pz)));
  const float tx = px - 0.5f, ty = py - 0.5f, tz = pz - 0.5f;
  const int ix = static_cast<int>(std::floor(tx)), iy = static_cast<int>(std::floor(ty));
  const int iz = static_cast<int>(std::floor(tz));
  const float fx = tx - ix, fy = ty - iy, fz = tz - iz;
  float sum = 0;
  for (int dz = 0; dz < 2; ++dz) for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx)
    sum += voxel(ix + dx, iy + dy, iz + dz) * (dx ? fx : 1 - fx) *
           (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz);
  return sum;
}
bool execute(unsigned int* output, Volume& volume, const std::vector<unsigned char>& data,
             float z, bool linear, bool verify) {
  const dim3 threads(16, 16), blocks((kWidth + 15) / 16, (kHeight + 15) / 16);
  render<<<blocks, threads>>>(output, z, volume.texture);
  if (!glx_window::cuda_check(cudaGetLastError(), "render")) return false;
  if (!verify) return true;
  std::vector<unsigned int> pixels(kWidth * kHeight);
  if (!glx_window::cuda_check(cudaMemcpy(pixels.data(), output, kOutputBytes, cudaMemcpyDeviceToHost),
                              "cudaMemcpy(output)")) return false;
  for (int y = 0; y < kHeight; ++y) for (int x = 0; x < kWidth; ++x) {
    const float expected = reference(data, x, y, z, linear);
    if (std::fabs(static_cast<float>(pixels[y * kWidth + x]) - expected) > 2.0f) {
      std::cerr << "Mismatch at (" << x << ", " << y << "), z=" << z
                << ": " << pixels[y * kWidth + x] << " expected " << expected << '\n';
      return false;
    }
  }
  return true;
}
bool load(const char* path, std::vector<unsigned char>& data) {
  std::ifstream file(path, std::ios::binary);
  if (!file) { std::cerr << "Cannot open volume: " << path << '\n'; return false; }
  data.resize(kVolumeBytes);
  if (!file.read(reinterpret_cast<char*>(data.data()), kVolumeBytes)) {
    std::cerr << "Truncated volume: " << path << '\n'; return false;
  }
  return true;
}
}  // namespace
namespace simple_texture3d {
int run_demo(const char* path, bool kernel_test, bool self_test) {
  if (!path || !*path) { std::cerr << "A volume path is required\n"; return EXIT_FAILURE; }
  std::vector<unsigned char> data;
  if (!load(path, data)) return EXIT_FAILURE;
  if (kernel_test) {
    Volume volume;
    if (!volume.initialize(data)) return EXIT_FAILURE;
    unsigned int* output = nullptr;
    if (!glx_window::cuda_check(cudaMalloc(&output, kOutputBytes), "cudaMalloc")) return EXIT_FAILURE;
    bool ok = execute(output, volume, data, 0.5f, true, true) &&
              execute(output, volume, data, 0.13f, true, true) &&
              volume.filter(false) && execute(output, volume, data, 0.5f, false, true);
    ok = glx_window::cuda_check(cudaFree(output), "cudaFree") && ok;
    ok = volume.release() && ok;
    std::cout << (ok ? "Kernel test PASSED" : "Kernel test FAILED") << '\n';
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  glx_window::Window window;
  if (!window.open("CUDA 3D texture", kWidth, kHeight)) {
    std::cout << "SKIP: OpenGL window unavailable\n"; return 77;
  }
  const int selection = glx_window::select_cuda_device();
  if (selection != 0) return selection;
  Volume volume;
  glx_window::Pbo pbo;
  if (!volume.initialize(data) || !pbo.create(kOutputBytes)) return EXIT_FAILURE;
  bool ok = true, linear = true, animate = true, rendered = false;
  float z = 0.5f;
  do {
    char key = 0;
    if (!window.events(key)) break;
    if (key == ' ') animate = !animate;
    if (key == '+' || key == '=') z += 0.01f;
    if (key == '-') z -= 0.01f;
    if (key == 'f') { linear = !linear; if (!volume.filter(linear)) { ok = false; break; } }
    void* pointer = nullptr;
    std::size_t bytes = 0;
    if (!pbo.map(&pointer, &bytes) || bytes < kOutputBytes) {
      if (bytes < kOutputBytes) std::cerr << "Mapped PBO is too small\n";
      ok = false; break;
    }
    if (!execute(static_cast<unsigned int*>(pointer), volume, data, z, linear, self_test) || !pbo.unmap()) {
      ok = false; break;
    }
    window.draw(pbo.id, kWidth, kHeight);
    if (!glx_window::gl_check("draw")) { ok = false; break; }
    rendered = true;
    if (self_test) break;
    if (animate) z += 0.01f;
    std::this_thread::sleep_for(std::chrono::milliseconds(16));
  } while (true);
  ok = pbo.release() && ok;
  ok = volume.release() && ok;
  if (self_test && !rendered) {
    std::cerr << "Interop test did not render a frame\n";
    ok = false;
  }
  if (self_test) std::cout << (ok ? "Interop test PASSED" : "Interop test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
}  // namespace simple_texture3d

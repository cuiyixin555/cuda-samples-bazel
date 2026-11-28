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
#include "simple_cuda2gl.h"
#include "glx_window.h"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

namespace {
constexpr int kWidth = 512, kHeight = 512;
constexpr std::size_t kBytes = kWidth * kHeight * sizeof(unsigned int);
__global__ void generate(unsigned int* output) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < kWidth && y < kHeight)
    output[y * kWidth + x] = ((x & 0x20) ? 100u << 16 : 0u) | ((y & 0x20) ? 100u : 0u);
}
bool render(unsigned int* pointer, bool verify) {
  const dim3 threads(16, 16);
  const dim3 blocks((kWidth + 15) / 16, (kHeight + 15) / 16);
  generate<<<blocks, threads>>>(pointer);
  if (!glx_window::cuda_check(cudaGetLastError(), "generate")) return false;
  if (!verify) return true;
  std::vector<unsigned int> output(kWidth * kHeight);
  if (!glx_window::cuda_check(cudaMemcpy(output.data(), pointer, kBytes, cudaMemcpyDeviceToHost),
                              "cudaMemcpy(result)")) return false;
  for (int y = 0; y < kHeight; ++y) for (int x = 0; x < kWidth; ++x) {
    const unsigned int expected = ((x & 0x20) ? 100u << 16 : 0u) | ((y & 0x20) ? 100u : 0u);
    if (output[y * kWidth + x] != expected) {
      std::cerr << "Mismatch at (" << x << ", " << y << ")\n"; return false;
    }
  }
  return true;
}
}  // namespace
namespace simple_cuda2gl {
int run_demo(bool kernel_test, bool self_test) {
  if (kernel_test) {
    unsigned int* pointer = nullptr;
    if (!glx_window::cuda_check(cudaMalloc(&pointer, kBytes), "cudaMalloc")) return EXIT_FAILURE;
    bool ok = render(pointer, true);
    ok = glx_window::cuda_check(cudaFree(pointer), "cudaFree") && ok;
    std::cout << (ok ? "Kernel test PASSED" : "Kernel test FAILED") << '\n';
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  glx_window::Window window;
  if (!window.open("CUDA OpenGL post-processing", kWidth, kHeight)) {
    std::cout << "SKIP: OpenGL window unavailable\n"; return 77;
  }
  const int selection = glx_window::select_cuda_device();
  if (selection != 0) return selection;
  glx_window::Pbo pbo;
  if (!pbo.create(kBytes)) return EXIT_FAILURE;
  bool enabled = true, ok = true, rendered = false;
  do {
    char key = 0;
    if (!window.events(key)) break;
    if (key == ' ') enabled = !enabled;
    if (enabled) {
      void* pointer = nullptr;
      std::size_t bytes = 0;
      if (!pbo.map(&pointer, &bytes) || bytes < kBytes) {
        if (bytes < kBytes) std::cerr << "Mapped PBO is too small\n";
        ok = false; break;
      }
      if (!render(static_cast<unsigned int*>(pointer), self_test) || !pbo.unmap()) { ok = false; break; }
      window.draw(pbo.id, kWidth, kHeight);
      if (!glx_window::gl_check("draw")) { ok = false; break; }
      rendered = true;
    }
    if (self_test) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(16));
  } while (true);
  ok = pbo.release() && ok;
  if (self_test && !rendered) {
    std::cerr << "Interop test did not render a frame\n";
    ok = false;
  }
  if (self_test) std::cout << (ok ? "Interop test PASSED" : "Interop test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
}  // namespace simple_cuda2gl

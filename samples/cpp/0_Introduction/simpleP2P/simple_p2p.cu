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
#include "simple_p2p.h"
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>

namespace {
constexpr int kCount = (1 << 20) + 3;
constexpr std::size_t kBytes = kCount * sizeof(float);
constexpr int kCopies = 10;

bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}
__global__ void twice(const float* src, float* dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kCount) dst[i] = src[i] * 2.0f;
}
class Resources {
 public:
  ~Resources() { release(); }
  bool release() {
    bool ok = true;
    for (int i = 0; i < 2; ++i) {
      if (device[i] < 0) continue;
      if (!check(cudaSetDevice(device[i]), "cudaSetDevice(cleanup)")) { ok = false; continue; }
      if (buffer[i]) {
        ok = check(cudaFree(buffer[i]), "cudaFree") && ok;
        buffer[i] = nullptr;
      }
      if (peer_enabled[i]) {
        ok = check(cudaDeviceDisablePeerAccess(device[1 - i]), "cudaDeviceDisablePeerAccess") && ok;
        peer_enabled[i] = false;
      }
    }
    if (host) { ok = check(cudaFreeHost(host), "cudaFreeHost") && ok; host = nullptr; }
    return ok;
  }
  int device[2] = {-1, -1};
  float* buffer[2] = {nullptr, nullptr};
  float* host = nullptr;
  bool peer_enabled[2] = {false, false};
};
}  // namespace

namespace simple_p2p {
int run_demo() {
  if (sizeof(void*) != 8) { std::cout << "SKIP: 64-bit platform required\n"; return 77; }
  int count = 0;
  if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount")) return EXIT_FAILURE;
  if (count < 2) { std::cout << "SKIP: at least two GPUs are required\n"; return 77; }
  Resources r;
  for (int i = 0; i < count && r.device[0] < 0; ++i) {
    cudaDeviceProp a{};
    if (!check(cudaGetDeviceProperties(&a, i), "cudaGetDeviceProperties")) return EXIT_FAILURE;
    if (!a.unifiedAddressing) continue;
    for (int j = i + 1; j < count; ++j) {
      cudaDeviceProp b{};
      int ab = 0, ba = 0;
      if (!check(cudaGetDeviceProperties(&b, j), "cudaGetDeviceProperties") ||
          !check(cudaDeviceCanAccessPeer(&ab, i, j), "cudaDeviceCanAccessPeer") ||
          !check(cudaDeviceCanAccessPeer(&ba, j, i), "cudaDeviceCanAccessPeer"))
        return EXIT_FAILURE;
      if (b.unifiedAddressing && ab && ba) { r.device[0] = i; r.device[1] = j; break; }
    }
  }
  if (r.device[0] < 0) { std::cout << "SKIP: no mutually accessible UVA GPU pair\n"; return 77; }
  for (int i = 0; i < 2; ++i) {
    if (!check(cudaSetDevice(r.device[i]), "cudaSetDevice") ||
        !check(cudaDeviceEnablePeerAccess(r.device[1 - i], 0), "cudaDeviceEnablePeerAccess"))
      return EXIT_FAILURE;
    r.peer_enabled[i] = true;
    if (!check(cudaMalloc(&r.buffer[i], kBytes), "cudaMalloc")) return EXIT_FAILURE;
  }
  if (!check(cudaMallocHost(&r.host, kBytes), "cudaMallocHost")) return EXIT_FAILURE;
  for (int i = 0; i < kCount; ++i) r.host[i] = static_cast<float>(i % 4096);
  if (!check(cudaSetDevice(r.device[0]), "cudaSetDevice") ||
      !check(cudaMemcpy(r.buffer[0], r.host, kBytes, cudaMemcpyDefault), "cudaMemcpy(initial)"))
    return EXIT_FAILURE;
  for (int i = 0; i < kCopies; ++i) {
    const int src = i % 2, dst = 1 - src;
    if (!check(cudaMemcpy(r.buffer[dst], r.buffer[src], kBytes, cudaMemcpyDefault),
               "cudaMemcpy(peer)")) return EXIT_FAILURE;
  }
  if (!check(cudaSetDevice(r.device[1]), "cudaSetDevice")) return EXIT_FAILURE;
  twice<<<(kCount + 255) / 256, 256>>>(r.buffer[0], r.buffer[1]);
  if (!check(cudaGetLastError(), "twice(peer 0->1)") ||
      !check(cudaDeviceSynchronize(), "cudaDeviceSynchronize") ||
      !check(cudaSetDevice(r.device[0]), "cudaSetDevice")) return EXIT_FAILURE;
  twice<<<(kCount + 255) / 256, 256>>>(r.buffer[1], r.buffer[0]);
  if (!check(cudaGetLastError(), "twice(peer 1->0)") ||
      !check(cudaDeviceSynchronize(), "cudaDeviceSynchronize") ||
      !check(cudaMemcpy(r.host, r.buffer[0], kBytes, cudaMemcpyDefault), "cudaMemcpy(result)"))
    return EXIT_FAILURE;
  for (int i = 0; i < kCount; ++i) {
    const float expected = static_cast<float>(i % 4096) * 4.0f;
    if (r.host[i] != expected) {
      std::cerr << "Mismatch at " << i << ": " << r.host[i] << " != " << expected << '\n';
      return EXIT_FAILURE;
    }
  }
  std::cout << "Verified peer copies and kernels on GPUs " << r.device[0] << " and " << r.device[1] << '\n';
  const bool ok = r.release();
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
}  // namespace simple_p2p

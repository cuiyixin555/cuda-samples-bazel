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
#include "topology_query.h"
#include <cuda_runtime.h>
#include <iostream>

namespace {
bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}
}  // namespace

namespace topology_query {
bool run_demo() {
  int count = 0;
  if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount")) return false;
  if (count <= 0) {
    std::cerr << "No CUDA-capable devices were detected\n";
    return false;
  }

  std::cout << "CUDA system topology (" << count << " device(s))\n";
  for (int first = 0; first < count; ++first) {
    for (int second = 0; second < count; ++second) {
      if (first == second) continue;
      int accessible = 0, performance_rank = 0, native_atomics = 0;
      if (!check(cudaDeviceGetP2PAttribute(&accessible, cudaDevP2PAttrAccessSupported,
                                           first, second),
                 "cudaDeviceGetP2PAttribute(access)") ||
          !check(cudaDeviceGetP2PAttribute(&performance_rank, cudaDevP2PAttrPerformanceRank,
                                           first, second),
                 "cudaDeviceGetP2PAttribute(performance rank)") ||
          !check(cudaDeviceGetP2PAttribute(&native_atomics, cudaDevP2PAttrNativeAtomicSupported,
                                           first, second),
                 "cudaDeviceGetP2PAttribute(native atomics)")) return false;
      if (accessible) {
        std::cout << "GPU" << first << " -> GPU" << second << ":\n"
                  << "  * Native atomics: " << (native_atomics ? "yes" : "no") << '\n'
                  << "  * Performance rank: " << performance_rank << '\n';
      }
    }
  }
  for (int device = 0; device < count; ++device) {
    int host_atomics = 0;
    if (!check(cudaDeviceGetAttribute(&host_atomics, cudaDevAttrHostNativeAtomicSupported, device),
               "cudaDevAttrHostNativeAtomicSupported")) return false;
    std::cout << "GPU" << device << " <-> CPU:\n"
              << "  * Native host atomics: " << (host_atomics ? "yes" : "no") << '\n';
  }
  return true;
}
}  // namespace topology_query

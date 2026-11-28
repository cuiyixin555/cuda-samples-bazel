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

#include "simple_vote_intrinsics.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdlib>
#include <iostream>

namespace {

constexpr int kWarp = 32;
constexpr int kThreads = kWarp * 4;

struct Result {
  int any;
  int all;
  int threshold_any;
  int threshold_all;
  int half_any;
  int half_all;
};

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

__global__ void vote(Result* results) {
  const int index = threadIdx.x;
  const int warp = index / kWarp;
  const int lane = index % kWarp;
  const bool predicate = warp == 3 || ((warp == 1 || warp == 2) && lane % 2);
  const bool threshold = index >= kWarp + kWarp / 2;
  const unsigned int half_mask = lane < 16 ? 0x0000ffffu : 0xffff0000u;
  Result result;
  result.any = __any_sync(0xffffffffu, predicate);
  result.all = __all_sync(0xffffffffu, predicate);
  result.threshold_any = __any_sync(0xffffffffu, threshold);
  result.threshold_all = __all_sync(0xffffffffu, threshold);
  result.half_any = __any_sync(half_mask, threshold);
  result.half_all = __all_sync(half_mask, threshold);
  results[index] = result;
}

}  // namespace

namespace simple_vote_intrinsics {

int run_demo() {
  int device = 0;
  cudaDeviceProp properties{};
  if (!check_cuda(cudaGetDevice(&device), "cudaGetDevice") ||
      !check_cuda(cudaGetDeviceProperties(&properties, device),
                  "cudaGetDeviceProperties")) {
    return EXIT_FAILURE;
  }
  if (properties.warpSize != kWarp) {
    std::cout << "SKIPPED: this demo requires 32-thread warps\n";
    return 77;
  }

  Result* device_results = nullptr;
  constexpr std::size_t bytes = kThreads * sizeof(Result);
  if (!check_cuda(cudaMalloc(&device_results, bytes), "cudaMalloc")) {
    return EXIT_FAILURE;
  }
  vote<<<1, kThreads>>>(device_results);
  std::array<Result, kThreads> results{};
  bool ok = check_cuda(cudaGetLastError(), "vote") &&
            check_cuda(cudaMemcpy(results.data(), device_results, bytes,
                                  cudaMemcpyDeviceToHost), "cudaMemcpy");
  if (ok) {
    for (int i = 0; i < kThreads; ++i) {
      const int warp = i / kWarp;
      const Result expected{warp != 0, warp == 3, warp >= 1, warp >= 2,
                            i >= 48, i >= 48};
      const Result& actual = results[i];
      if (actual.any != expected.any || actual.all != expected.all ||
          actual.threshold_any != expected.threshold_any ||
          actual.threshold_all != expected.threshold_all ||
          actual.half_any != expected.half_any ||
          actual.half_all != expected.half_all) {
        std::cerr << "Unexpected vote result for thread " << i << '\n';
        ok = false;
        break;
      }
    }
  }
  ok = check_cuda(cudaFree(device_results), "cudaFree") && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_vote_intrinsics

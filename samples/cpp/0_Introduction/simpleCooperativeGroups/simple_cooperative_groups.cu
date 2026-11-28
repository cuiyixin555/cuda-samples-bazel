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

#include "simple_cooperative_groups.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdlib>
#include <iostream>

namespace cg = cooperative_groups;

namespace {

constexpr int kBlockSize = 64;
constexpr int kTileSize = 16;
constexpr int kResults = 1 + kBlockSize / kTileSize;

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

template <typename Group>
__device__ int reduce_rank(Group group, int* workspace) {
  const int rank = group.thread_rank();
  int value = rank;
  for (int stride = group.size() / 2; stride > 0; stride /= 2) {
    workspace[rank] = value;
    group.sync();
    if (rank < stride) {
      value += workspace[rank + stride];
    }
    group.sync();
  }
  return value;
}

__global__ void group_sums(int* output) {
  __shared__ int workspace[kBlockSize];
  const cg::thread_block block = cg::this_thread_block();
  const int block_sum = reduce_rank(block, workspace);
  if (block.thread_rank() == 0) {
    output[0] = block_sum;
  }
  block.sync();

  const auto tile = cg::tiled_partition<kTileSize>(block);
  const int offset = block.thread_rank() - tile.thread_rank();
  const int tile_sum = reduce_rank(tile, workspace + offset);
  if (tile.thread_rank() == 0) {
    output[1 + offset / kTileSize] = tile_sum;
  }
}

}  // namespace

namespace simple_cooperative_groups {

int run_demo() {
  int* device_results = nullptr;
  if (!check_cuda(cudaMalloc(&device_results, kResults * sizeof(int)),
                  "cudaMalloc")) {
    return EXIT_FAILURE;
  }

  group_sums<<<1, kBlockSize>>>(device_results);
  bool ok = check_cuda(cudaGetLastError(), "group_sums");
  std::array<int, kResults> results{};
  if (ok) {
    ok = check_cuda(cudaMemcpy(results.data(), device_results,
                               sizeof(results), cudaMemcpyDeviceToHost),
                    "cudaMemcpy");
  }
  if (ok) {
    for (int i = 0; i < kResults; ++i) {
      const int size = i == 0 ? kBlockSize : kTileSize;
      const int expected = size * (size - 1) / 2;
      if (results[i] != expected) {
        std::cerr << "Group " << i << ": got " << results[i]
                  << ", expected " << expected << '\n';
        ok = false;
      } else {
        std::cout << "Group " << i << ": sum = " << results[i] << '\n';
      }
    }
  }
  ok = check_cuda(cudaFree(device_results), "cudaFree") && ok;
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace simple_cooperative_groups

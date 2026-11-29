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

#include "sortingNetworks.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <utility>
#include <vector>

namespace {
__device__ void compare_and_swap(unsigned int& key_a, unsigned int& val_a,
                                 unsigned int& key_b, unsigned int& val_b,
                                 unsigned int direction) {
  if ((key_a > key_b) == direction) {
    unsigned int tk = key_a, tv = val_a;
    key_a = key_b; val_a = val_b;
    key_b = tk; val_b = tv;
  }
}

__global__ void bitonic_merge(unsigned int* keys, unsigned int* values,
                              unsigned int n, unsigned int size,
                              unsigned int stride, unsigned int direction) {
  unsigned int pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= n / 2) return;
  unsigned int block_pair = pair & (n / 2 - 1);
  unsigned int compare_direction = direction ^ ((block_pair & (size / 2)) != 0);
  unsigned int pos = 2 * pair - (pair & (stride - 1));
  unsigned int key_a = keys[pos];
  unsigned int val_a = values[pos];
  unsigned int key_b = keys[pos + stride];
  unsigned int val_b = values[pos + stride];
  compare_and_swap(key_a, val_a, key_b, val_b, compare_direction);
  keys[pos] = key_a; values[pos] = val_a;
  keys[pos + stride] = key_b; values[pos + stride] = val_b;
}
}  // namespace

namespace sorting_networks_demo {
bool run_demo() {
  constexpr unsigned int n = 65536;
  constexpr unsigned int threads = 256;
  std::vector<unsigned int> keys(n), values(n);
  unsigned int seed = 2001;
  for (unsigned int i = 0; i < n; ++i) {
    seed = seed * 1103515245u + 12345u;
    keys[i] = i;
    values[i] = i;
  }
  for (unsigned int i = n; i > 1; --i) {
    seed = seed * 1103515245u + 12345u;
    unsigned int j = seed % i;
    unsigned int tk = keys[i - 1];
    keys[i - 1] = keys[j];
    keys[j] = tk;
  }
  std::vector<std::pair<unsigned int, unsigned int>> cpu_pairs(n);
  for (unsigned int i = 0; i < n; ++i) cpu_pairs[i] = {keys[i], values[i]};
  std::sort(cpu_pairs.begin(), cpu_pairs.end());
  unsigned int* d_keys = nullptr;
  unsigned int* d_values = nullptr;
  cudaMalloc(&d_keys, n * sizeof(unsigned int));
  cudaMalloc(&d_values, n * sizeof(unsigned int));
  cudaMemcpy(d_keys, keys.data(), n * sizeof(unsigned int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_values, values.data(), n * sizeof(unsigned int), cudaMemcpyHostToDevice);
  for (unsigned int size = 2; size <= n; size <<= 1) {
    for (unsigned int stride = size / 2; stride > 0; stride >>= 1) {
      unsigned int blocks = (n / 2 + threads - 1) / threads;
      bitonic_merge<<<blocks, threads>>>(d_keys, d_values, n, size, stride, 1);
    }
  }
  cudaDeviceSynchronize();
  cudaMemcpy(keys.data(), d_keys, n * sizeof(unsigned int), cudaMemcpyDeviceToHost);
  cudaMemcpy(values.data(), d_values, n * sizeof(unsigned int), cudaMemcpyDeviceToHost);
  bool passed = true;
  for (unsigned int i = 0; i < n; ++i)
    if (keys[i] != cpu_pairs[i].first || values[i] != cpu_pairs[i].second) {
      passed = false;
      break;
    }
  std::cout << "Sorted key/value pairs: " << n << "\n";
  cudaFree(d_values);
  cudaFree(d_keys);
  return passed;
}
}  // namespace sorting_networks_demo

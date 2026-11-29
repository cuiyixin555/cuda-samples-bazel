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
 * PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "cdpAdvancedQuicksort.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr int kInsertionThreshold = 32;
constexpr int kMaximumDepth = 32;

__device__ void insertion_sort(unsigned int* values, int first, int last) {
  for (int i = first + 1; i <= last; ++i) {
    const unsigned int value = values[i];
    int j = i;
    while (j > first && values[j - 1] > value) {
      values[j] = values[j - 1];
      --j;
    }
    values[j] = value;
  }
}

__device__ void sift_down(unsigned int* values, int first, int root, int end) {
  while (root * 2 + 1 <= end) {
    int child = root * 2 + 1;
    if (child + 1 <= end && values[first + child] < values[first + child + 1]) {
      ++child;
    }
    if (values[first + root] >= values[first + child]) return;
    const unsigned int tmp = values[first + root];
    values[first + root] = values[first + child];
    values[first + child] = tmp;
    root = child;
  }
}

__device__ void heap_sort(unsigned int* values, int first, int last) {
  const int count = last - first + 1;
  for (int start = count / 2 - 1; start >= 0; --start) {
    sift_down(values, first, start, count - 1);
  }
  for (int end = count - 1; end > 0; --end) {
    const unsigned int tmp = values[first];
    values[first] = values[first + end];
    values[first + end] = tmp;
    sift_down(values, first, 0, end - 1);
  }
}

__device__ unsigned int median_of_three(unsigned int a, unsigned int b,
                                        unsigned int c) {
  if (a < b) {
    if (b < c) return b;
    return a < c ? c : a;
  }
  if (a < c) return a;
  return b < c ? c : b;
}

__global__ void advanced_quicksort(unsigned int* values, int first, int last,
                                   int depth);

__global__ void advanced_quicksort(unsigned int* values, int first, int last,
                                   int depth) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || first >= last) return;
  const int count = last - first + 1;
  if (count <= kInsertionThreshold) {
    insertion_sort(values, first, last);
    return;
  }
  if (depth >= kMaximumDepth) {
    heap_sort(values, first, last);
    return;
  }

  const unsigned int pivot =
      median_of_three(values[first], values[first + count / 2], values[last]);
  int less = first;
  int current = first;
  int greater = last;
  while (current <= greater) {
    if (values[current] < pivot) {
      const unsigned int tmp = values[less];
      values[less++] = values[current];
      values[current++] = tmp;
    } else if (values[current] > pivot) {
      const unsigned int tmp = values[greater];
      values[greater--] = values[current];
      values[current] = tmp;
    } else {
      ++current;
    }
  }

  if (first < less - 1) {
    advanced_quicksort<<<1, 1>>>(values, first, less - 1, depth + 1);
  }
  if (greater + 1 < last) {
    advanced_quicksort<<<1, 1>>>(values, greater + 1, last, depth + 1);
  }
}

int select_device() {
  int count = 0;
  cudaError_t status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) {
    std::fprintf(stderr, "SKIP: no CUDA device is available\n");
    return 77;
  }
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(status));
    return 1;
  }
  int device = 0;
  status = cudaGetDevice(&device);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDevice: %s\n", cudaGetErrorString(status));
    return 1;
  }
  cudaDeviceProp properties{};
  status = cudaGetDeviceProperties(&properties, device);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceProperties: %s\n", cudaGetErrorString(status));
    return 1;
  }
  if (properties.major < 3 ||
      (properties.major == 3 && properties.minor < 5)) {
    std::fprintf(stderr, "SKIP: CUDA Dynamic Parallelism needs compute "
                         "capability 3.5 or newer (found %d.%d)\n",
                 properties.major, properties.minor);
    return 77;
  }
  return 0;
}

}  // namespace

int cdp_advanced_quicksort::run() {
  const int device_status = select_device();
  if (device_status != 0) return device_status;

  constexpr std::size_t kCount = 32768;
  std::mt19937 generator(2026);
  std::uniform_int_distribution<unsigned int> distribution(0, 511);
  std::vector<unsigned int> input(kCount);
  for (auto& value : input) value = distribution(generator);
  std::vector<unsigned int> expected = input;
  std::sort(expected.begin(), expected.end());

  unsigned int* device_values = nullptr;
  cudaError_t status =
      cudaMalloc(&device_values, input.size() * sizeof(input.front()));
  if (status == cudaSuccess) {
    status = cudaMemcpy(device_values, input.data(),
                        input.size() * sizeof(input.front()),
                        cudaMemcpyHostToDevice);
  }
  if (status == cudaSuccess) {
    advanced_quicksort<<<1, 1>>>(device_values, 0,
                                 static_cast<int>(input.size()) - 1, 0);
    status = cudaGetLastError();
  }
  if (status == cudaSuccess) status = cudaDeviceSynchronize();
  if (status == cudaSuccess) {
    status = cudaMemcpy(input.data(), device_values,
                        input.size() * sizeof(input.front()),
                        cudaMemcpyDeviceToHost);
  }
  if (device_values != nullptr) {
    const cudaError_t free_status = cudaFree(device_values);
    if (status == cudaSuccess) status = free_status;
  }
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA advanced quicksort failed: %s\n",
                 cudaGetErrorString(status));
    return 1;
  }
  if (input != expected) {
    std::fprintf(stderr, "FAIL: device quicksort differs from std::sort\n");
    return 1;
  }
  std::printf("PASS: dynamic three-way quicksort sorted %zu duplicate-rich "
              "values and matches std::sort\n",
              input.size());
  return 0;
}

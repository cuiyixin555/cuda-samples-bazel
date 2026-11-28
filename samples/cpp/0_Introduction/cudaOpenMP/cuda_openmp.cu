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

#include "cuda_openmp.h"

#include <cuda_runtime.h>
#include <omp.h>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

constexpr int kElementsPerDevice = 8192;
constexpr int kIncrement = 3;

bool check_cuda(cudaError_t status, const char* operation, int device) {
  if (status == cudaSuccess) {
    return true;
  }
  std::fprintf(stderr, "Device %d: %s failed: %s\n", device, operation,
               cudaGetErrorString(status));
  return false;
}

__global__ void increment(int* data) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < kElementsPerDevice) {
    data[index] += kIncrement;
  }
}

bool process_device(int device, int* host) {
  if (!check_cuda(cudaSetDevice(device), "cudaSetDevice", device)) {
    return false;
  }
  int* data = nullptr;
  constexpr std::size_t bytes = kElementsPerDevice * sizeof(int);
  if (!check_cuda(cudaMalloc(&data, bytes), "cudaMalloc", device)) {
    return false;
  }
  bool ok = check_cuda(cudaMemcpy(data, host, bytes, cudaMemcpyHostToDevice),
                       "cudaMemcpy(host-to-device)", device);
  if (ok) {
    constexpr int threads = 128;
    increment<<<(kElementsPerDevice + threads - 1) / threads, threads>>>(data);
    ok = check_cuda(cudaGetLastError(), "increment", device) &&
         check_cuda(cudaMemcpy(host, data, bytes, cudaMemcpyDeviceToHost),
                    "cudaMemcpy(device-to-host)", device);
  }
  return check_cuda(cudaFree(data), "cudaFree", device) && ok;
}

}  // namespace

namespace cuda_openmp {

int run_demo() {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && device_count == 0)) {
    std::printf("SKIPPED: no CUDA devices available\n");
    return 77;
  }
  if (!check_cuda(status, "cudaGetDeviceCount", 0)) {
    return EXIT_FAILURE;
  }
  if (device_count > (std::numeric_limits<int>::max() - kIncrement) /
                         kElementsPerDevice) {
    std::fprintf(stderr, "Too many CUDA devices for input indexing\n");
    return EXIT_FAILURE;
  }

  const int count = device_count * kElementsPerDevice;
  std::vector<int> data(count);
  std::vector<int> success(device_count, 0);
  for (int i = 0; i < count; ++i) {
    data[i] = i;
  }

#pragma omp parallel for num_threads(device_count)
  for (int device = 0; device < device_count; ++device) {
    std::printf("OpenMP thread %d processing device %d\n",
                omp_get_thread_num(), device);
    success[device] =
        process_device(device, data.data() + device * kElementsPerDevice);
  }

  bool ok = true;
  for (int device = 0; device < device_count; ++device) {
    if (!success[device]) {
      ok = false;
    }
  }
  if (ok) {
    for (int i = 0; i < count; ++i) {
      if (data[i] != i + kIncrement) {
        std::fprintf(stderr, "Mismatch at %d: got %d, expected %d\n",
                     i, data[i], i + kIncrement);
        ok = false;
        break;
      }
    }
  }
  std::printf("%s\n", ok ? "Test PASSED" : "Test FAILED");
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace cuda_openmp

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

#include "Mandelbrot.h"

#include <cuda_runtime.h>

#include <vector>

namespace {
__host__ __device__ int escape_count(float cr, float ci, int max_iterations) {
  float real = 0.0f, imag = 0.0f;
  int iteration = 0;
  while (real * real + imag * imag <= 4.0f &&
         iteration < max_iterations) {
    const float next_real = real * real - imag * imag + cr;
    imag = 2.0f * real * imag + ci;
    real = next_real;
    ++iteration;
  }
  return iteration;
}

__global__ void mandelbrot_kernel(int* counts, int width, int height,
                                  int max_iterations) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= width * height) return;
  const int x = index % width;
  const int y = index / width;
  const float cr = -2.2f + 3.0f * x / (width - 1);
  const float ci = -1.3f + 2.6f * y / (height - 1);
  counts[index] = escape_count(cr, ci, max_iterations);
}
}  // namespace

namespace mandelbrot {
bool run_demo() {
  constexpr int width = 64, height = 48, max_iterations = 128;
  constexpr int count = width * height;
  std::vector<int> reference(count), gpu(count);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const float cr = -2.2f + 3.0f * x / (width - 1);
      const float ci = -1.3f + 2.6f * y / (height - 1);
      reference[y * width + x] = escape_count(cr, ci, max_iterations);
    }
  }
  int* device_counts = nullptr;
  const size_t bytes = count * sizeof(int);
  if (cudaMalloc(&device_counts, bytes) != cudaSuccess) return false;
  bool ok = true;
  mandelbrot_kernel<<<(count + 127) / 128, 128>>>(device_counts, width, height,
                                                  max_iterations);
  ok = cudaGetLastError() == cudaSuccess &&
       cudaDeviceSynchronize() == cudaSuccess &&
       cudaMemcpy(gpu.data(), device_counts, bytes, cudaMemcpyDeviceToHost) ==
           cudaSuccess;
  cudaFree(device_counts);
  return ok && gpu == reference;
}
}  // namespace mandelbrot

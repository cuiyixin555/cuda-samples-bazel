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
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

/*
 * Sobol sequence generation follows the Gray-code recurrence described by
 * Bratley and Fox, as adapted for CUDA in the NVIDIA SobolQRNG sample.
 */

#include "sobol_qrng.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

__global__ void sobol_kernel(int vectors, int dimensions,
                             const unsigned int* directions, float* output) {
  const unsigned int flat =
      blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int total = static_cast<unsigned int>(vectors * dimensions);
  if (flat >= total) return;
  const int dimension = flat / vectors;
  const unsigned int index = flat - dimension * vectors;
  const unsigned int gray = index ^ (index >> 1);
  unsigned int value = 0;
  const unsigned int* direction =
      directions + dimension * sobol_qrng::kDirectionBits;
  for (int bit = 0; bit < sobol_qrng::kDirectionBits; ++bit)
    if ((gray >> bit) & 1u) value ^= direction[bit];
  output[flat] = static_cast<float>(value) * (1.0f / 4294967296.0f);
}

}  // namespace

int sobol_qrng::generate_gpu(int vectors, int dimensions,
                             const std::uint32_t* directions, float* output) {
  int device_count = 0;
  cudaError_t error = cudaGetDeviceCount(&device_count);
  if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver ||
      (error == cudaSuccess && device_count == 0)) {
    std::fprintf(stderr, "SKIP: no usable CUDA device\n");
    return 77;
  }
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(error));
    return EXIT_FAILURE;
  }
  const size_t direction_bytes =
      static_cast<size_t>(dimensions) * kDirectionBits * sizeof(std::uint32_t);
  const size_t output_bytes =
      static_cast<size_t>(vectors) * dimensions * sizeof(float);
  std::uint32_t* d_directions = nullptr;
  float* d_output = nullptr;
  auto check = [](cudaError_t result, const char* operation) {
    if (result == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
    return false;
  };
  bool ok =
      check(cudaMalloc(&d_directions, direction_bytes), "cudaMalloc directions") &&
      check(cudaMalloc(&d_output, output_bytes), "cudaMalloc output") &&
      check(cudaMemcpy(d_directions, directions, direction_bytes,
                       cudaMemcpyHostToDevice),
            "copy directions");
  if (ok) {
    const unsigned int total = vectors * dimensions;
    sobol_kernel<<<(total + 255) / 256, 256>>>(vectors, dimensions,
                                               d_directions, d_output);
    ok = check(cudaGetLastError(), "sobol_kernel launch") &&
         check(cudaDeviceSynchronize(), "sobol_kernel execution") &&
         check(cudaMemcpy(output, d_output, output_bytes,
                          cudaMemcpyDeviceToHost),
               "copy sequence");
  }
  cudaFree(d_output);
  cudaFree(d_directions);
  return ok ? 0 : EXIT_FAILURE;
}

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

#include "quasirandom_generator.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

__device__ float moro_inverse_normal(unsigned int x) {
  const float a1 = 2.50662823884f;
  const float a2 = -18.61500062529f;
  const float a3 = 41.39119773534f;
  const float a4 = -25.44106049637f;
  const float c1 = 0.337475482272615f;
  const float c2 = 0.976169019091719f;
  const float c3 = 0.160797971491821f;
  const float c4 = 2.76438810333863e-2f;
  const float c5 = 3.8405729373609e-3f;
  const float c6 = 3.951896511919e-4f;
  const float c7 = 3.21767881768e-5f;
  const float c8 = 2.888167364e-7f;
  const float c9 = 3.960315187e-7f;
  const float b1 = -8.4735109309f;
  const float b2 = 23.08336743743f;
  const float b3 = -21.06224101826f;
  const float b4 = 3.13082909833f;

  bool negate = false;
  if (x >= 0x80000000u) {
    x = 0xffffffffu - x;
    negate = true;
  }
  const float x1 = 1.0f / static_cast<float>(0xffffffffu);
  const float p1 = x * x1 + x1 * 0.5f;
  const float p2 = p1 - 0.5f;
  float z;
  if (p2 > -0.42f) {
    const float square = p2 * p2;
    z = p2 * (((a4 * square + a3) * square + a2) * square + a1) /
        ((((b4 * square + b3) * square + b2) * square + b1) * square +
         1.0f);
  } else {
    z = __logf(-__logf(p1));
    z = -(c1 + z * (c2 + z * (c3 + z * (c4 + z * (c5 + z * (c6 + z *
         (c7 + z * (c8 + z * c9))))))));
  }
  return negate ? -z : z;
}

__global__ void niederreiter_kernel(const unsigned int* directions, int count,
                                    float* uniforms, float* normals) {
  const unsigned int flat = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int total = count * quasi_random::kDimensions;
  if (flat >= total) return;
  const unsigned int dimension = flat / count;
  const unsigned int index = flat - dimension * count;
  unsigned int value = 0;
  const unsigned int* direction =
      directions + dimension * quasi_random::kResolution;
  for (int bit = 0; bit < quasi_random::kResolution; ++bit)
    if ((index >> bit) & 1u) value ^= direction[bit];
  uniforms[flat] = (static_cast<float>(value) + 1.0f) *
                   (1.0f / static_cast<float>(0x80000001u));
  normals[flat] = moro_inverse_normal(value << 1);
}

}  // namespace

int quasi_random::generate_gpu(int count, const std::uint32_t* directions,
                               float* uniforms, float* normal_samples) {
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
      kDimensions * kResolution * sizeof(std::uint32_t);
  const size_t output_bytes =
      static_cast<size_t>(count) * kDimensions * sizeof(float);
  std::uint32_t* d_directions = nullptr;
  float *d_uniforms = nullptr, *d_normals = nullptr;
  auto check = [](cudaError_t result, const char* operation) {
    if (result == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
    return false;
  };
  bool ok =
      check(cudaMalloc(&d_directions, direction_bytes), "cudaMalloc directions") &&
      check(cudaMalloc(&d_uniforms, output_bytes), "cudaMalloc uniforms") &&
      check(cudaMalloc(&d_normals, output_bytes), "cudaMalloc normal samples") &&
      check(cudaMemcpy(d_directions, directions, direction_bytes,
                       cudaMemcpyHostToDevice),
            "copy directions");
  if (ok) {
    const unsigned int total = count * kDimensions;
    niederreiter_kernel<<<(total + 255) / 256, 256>>>(
        d_directions, count, d_uniforms, d_normals);
    ok = check(cudaGetLastError(), "niederreiter_kernel launch") &&
         check(cudaDeviceSynchronize(), "niederreiter_kernel execution") &&
         check(cudaMemcpy(uniforms, d_uniforms, output_bytes,
                          cudaMemcpyDeviceToHost),
               "copy uniform sequence") &&
         check(cudaMemcpy(normal_samples, d_normals, output_bytes,
                          cudaMemcpyDeviceToHost),
               "copy normal samples");
  }
  cudaFree(d_normals);
  cudaFree(d_uniforms);
  cudaFree(d_directions);
  return ok ? 0 : EXIT_FAILURE;
}

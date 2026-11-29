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
#include "eigenvalues.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
constexpr int kMatrixSize = 128;
constexpr int kBisectionIterations = 48;

bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

__global__ void bisect_eigenvalues(const float* diagonal, const float* off_diagonal,
                                   float* eigenvalues, int size) {
  const int eigenvalue_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (eigenvalue_index >= size) return;
  float lower = 0.0f;
  float upper = 4.0f;
  for (int iteration = 0; iteration < kBisectionIterations; ++iteration) {
    const float midpoint = 0.5f * (lower + upper);
    int negative_pivots = 0;
    float pivot = diagonal[0] - midpoint;
    if (pivot <= 0.0f) ++negative_pivots;
    for (int row = 1; row < size; ++row) {
      if (fabsf(pivot) < 1.0e-20f) pivot = -1.0e-20f;
      const float edge = off_diagonal[row - 1];
      pivot = diagonal[row] - midpoint - edge * edge / pivot;
      if (pivot <= 0.0f) ++negative_pivots;
    }
    if (negative_pivots <= eigenvalue_index) lower = midpoint;
    else upper = midpoint;
  }
  eigenvalues[eigenvalue_index] = 0.5f * (lower + upper);
}
}  // namespace

namespace eigenvalues {
bool run_demo() {
  std::vector<float> diagonal(kMatrixSize, 2.0f);
  std::vector<float> off_diagonal(kMatrixSize - 1, -1.0f);
  std::vector<float> result(kMatrixSize);
  float *device_diagonal = nullptr, *device_off_diagonal = nullptr, *device_result = nullptr;
  bool ok = check(cudaMalloc(&device_diagonal, diagonal.size() * sizeof(float)), "cudaMalloc(diagonal)") &&
            check(cudaMalloc(&device_off_diagonal, off_diagonal.size() * sizeof(float)),
                  "cudaMalloc(off_diagonal)") &&
            check(cudaMalloc(&device_result, result.size() * sizeof(float)), "cudaMalloc(eigenvalues)");
  if (ok) {
    ok = check(cudaMemcpy(device_diagonal, diagonal.data(), diagonal.size() * sizeof(float),
                         cudaMemcpyHostToDevice), "cudaMemcpy(diagonal)") &&
         check(cudaMemcpy(device_off_diagonal, off_diagonal.data(), off_diagonal.size() * sizeof(float),
                         cudaMemcpyHostToDevice), "cudaMemcpy(off_diagonal)");
  }
  if (ok) {
    constexpr int kThreads = 128;
    bisect_eigenvalues<<<(kMatrixSize + kThreads - 1) / kThreads, kThreads>>>(
        device_diagonal, device_off_diagonal, device_result, kMatrixSize);
    ok = check(cudaGetLastError(), "bisect_eigenvalues") &&
         check(cudaMemcpy(result.data(), device_result, result.size() * sizeof(float),
                          cudaMemcpyDeviceToHost), "cudaMemcpy(eigenvalues)");
  }
  for (int i = 0; ok && i < kMatrixSize; ++i) {
    const float expected = 2.0f - 2.0f * std::cos(
        static_cast<float>((i + 1) * 3.14159265358979323846 / (kMatrixSize + 1)));
    if (!std::isfinite(result[i]) || std::fabs(result[i] - expected) > 2.0e-5f ||
        (i > 0 && result[i] <= result[i - 1])) {
      std::cerr << "Eigenvalue mismatch at " << i << ": " << result[i]
                << ", expected " << expected << '\n';
      ok = false;
    }
  }
  if (device_result) ok = check(cudaFree(device_result), "cudaFree(eigenvalues)") && ok;
  if (device_off_diagonal) ok = check(cudaFree(device_off_diagonal), "cudaFree(off_diagonal)") && ok;
  if (device_diagonal) ok = check(cudaFree(device_diagonal), "cudaFree(diagonal)") && ok;
  if (ok) std::cout << "Verified " << kMatrixSize << " eigenvalues by GPU bisection\n";
  return ok;
}
}  // namespace eigenvalues

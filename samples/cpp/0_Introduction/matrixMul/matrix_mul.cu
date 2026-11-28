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

#include "matrix_mul.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

constexpr int kTile = 16;

bool check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return true;
  }
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

class Resources {
 public:
  ~Resources() { release(); }

  bool release() {
    bool ok = true;
    if (stop != nullptr) {
      ok = check_cuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)") && ok;
      stop = nullptr;
    }
    if (start != nullptr) {
      ok = check_cuda(cudaEventDestroy(start), "cudaEventDestroy(start)") && ok;
      start = nullptr;
    }
    if (c != nullptr) {
      ok = check_cuda(cudaFree(c), "cudaFree(c)") && ok;
      c = nullptr;
    }
    if (b != nullptr) {
      ok = check_cuda(cudaFree(b), "cudaFree(b)") && ok;
      b = nullptr;
    }
    if (a != nullptr) {
      ok = check_cuda(cudaFree(a), "cudaFree(a)") && ok;
      a = nullptr;
    }
    return ok;
  }

  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
};

__global__ void multiply(const float* a, const float* b, float* c,
                         int rows, int inner, int columns) {
  __shared__ float tile_a[kTile][kTile];
  __shared__ float tile_b[kTile][kTile];
  const int row = blockIdx.y * kTile + threadIdx.y;
  const int column = blockIdx.x * kTile + threadIdx.x;
  float sum = 0.0f;
  for (int base = 0; base < inner; base += kTile) {
    const int a_column = base + threadIdx.x;
    const int b_row = base + threadIdx.y;
    tile_a[threadIdx.y][threadIdx.x] =
        row < rows && a_column < inner ? a[row * inner + a_column] : 0.0f;
    tile_b[threadIdx.y][threadIdx.x] =
        b_row < inner && column < columns ? b[b_row * columns + column] : 0.0f;
    __syncthreads();
    for (int i = 0; i < kTile; ++i) {
      sum += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
    }
    __syncthreads();
  }
  if (row < rows && column < columns) {
    c[row * columns + column] = sum;
  }
}

bool run_case(int rows, int inner, int columns) {
  std::vector<float> a(rows * inner);
  std::vector<float> b(inner * columns);
  std::vector<float> c(rows * columns);
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = static_cast<float>(static_cast<int>(i % 7) - 3);
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = static_cast<float>(static_cast<int>(i % 5) - 2);
  }

  Resources device;
  const std::size_t a_bytes = a.size() * sizeof(float);
  const std::size_t b_bytes = b.size() * sizeof(float);
  const std::size_t c_bytes = c.size() * sizeof(float);
  if (!check_cuda(cudaMalloc(&device.a, a_bytes), "cudaMalloc(a)") ||
      !check_cuda(cudaMalloc(&device.b, b_bytes), "cudaMalloc(b)") ||
      !check_cuda(cudaMalloc(&device.c, c_bytes), "cudaMalloc(c)") ||
      !check_cuda(cudaEventCreate(&device.start), "cudaEventCreate(start)") ||
      !check_cuda(cudaEventCreate(&device.stop), "cudaEventCreate(stop)") ||
      !check_cuda(cudaMemcpy(device.a, a.data(), a_bytes, cudaMemcpyHostToDevice),
                  "cudaMemcpy(a)") ||
      !check_cuda(cudaMemcpy(device.b, b.data(), b_bytes, cudaMemcpyHostToDevice),
                  "cudaMemcpy(b)") ||
      !check_cuda(cudaEventRecord(device.start), "cudaEventRecord(start)")) {
    return false;
  }

  const dim3 block(kTile, kTile);
  const dim3 grid((columns + kTile - 1) / kTile, (rows + kTile - 1) / kTile);
  multiply<<<grid, block>>>(device.a, device.b, device.c, rows, inner, columns);
  if (!check_cuda(cudaGetLastError(), "multiply") ||
      !check_cuda(cudaEventRecord(device.stop), "cudaEventRecord(stop)") ||
      !check_cuda(cudaEventSynchronize(device.stop), "cudaEventSynchronize") ||
      !check_cuda(cudaMemcpy(c.data(), device.c, c_bytes, cudaMemcpyDeviceToHost),
                  "cudaMemcpy(c)")) {
    return false;
  }
  float milliseconds = 0.0f;
  if (!check_cuda(cudaEventElapsedTime(&milliseconds, device.start, device.stop),
                  "cudaEventElapsedTime")) {
    return false;
  }

  bool ok = true;
  for (int row = 0; row < rows && ok; ++row) {
    for (int column = 0; column < columns; ++column) {
      float expected = 0.0f;
      for (int i = 0; i < inner; ++i) {
        expected += a[row * inner + i] * b[i * columns + column];
      }
      if (c[row * columns + column] != expected) {
        std::cerr << "Mismatch at (" << row << ", " << column << "): "
                  << c[row * columns + column] << ", expected " << expected
                  << '\n';
        ok = false;
        break;
      }
    }
  }
  if (ok) {
    std::cout << rows << 'x' << inner << " * " << inner << 'x' << columns
              << ": " << milliseconds << " ms\n";
  }
  return device.release() && ok;
}

}  // namespace

namespace matrix_mul {

int run_demo() {
  const bool ok = run_case(1, 1, 1) && run_case(33, 47, 29) &&
                  run_case(320, 320, 640);
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace matrix_mul

/* Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

#include "libcuxxMdspan.h"

#include <cuda_runtime.h>
#include <cuda/mdspan>
#include <cuda/std/mdspan>

#include <cstdio>
#include <vector>

namespace {

constexpr int kRows = 8;
constexpr int kCols = 8;
using Extents2D = cuda::std::dextents<cuda::std::size_t, 2>;

template <typename Input, typename Output>
__global__ void transposeTile(Input input, Output output)
{
    __shared__ float storage[kRows * kCols];
    cuda::shared_memory_mdspan<float, Extents2D> tile(storage, Extents2D{kRows, kCols});
    const int row = threadIdx.y;
    const int col = threadIdx.x;
    tile(row, col) = input(row, col);
    __syncthreads();
    output(col, row) = tile(row, col);
}

bool checkCuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
    return false;
}

}  // namespace

int run_libcuxx_mdspan()
{
    int device_count = 0;
    if (!checkCuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount")) return 1;
    if (device_count == 0) {
        std::puts("SKIP: no CUDA device is available for CCCL mdspan.");
        return 77;
    }
    float *device_input = nullptr;
    float *device_output = nullptr;
    constexpr size_t count = kRows * kCols;
    const size_t bytes = count * sizeof(float);
    if (!checkCuda(cudaMalloc(&device_input, bytes), "cudaMalloc(input)") ||
        !checkCuda(cudaMalloc(&device_output, bytes), "cudaMalloc(output)")) {
        if (device_input) cudaFree(device_input);
        if (device_output) cudaFree(device_output);
        return 1;
    }
    std::vector<float> input(count);
    for (size_t i = 0; i < count; ++i) input[i] = static_cast<float>(i + 1);
    bool ok = checkCuda(cudaMemcpy(device_input, input.data(), bytes, cudaMemcpyHostToDevice),
                        "cudaMemcpy(input)");
    if (ok) {
        cuda::device_mdspan<const float, Extents2D> input_view(device_input, Extents2D{kRows, kCols});
        cuda::device_mdspan<float, Extents2D> output_view(device_output, Extents2D{kCols, kRows});
        transposeTile<<<1, dim3(kCols, kRows)>>>(input_view, output_view);
        ok = checkCuda(cudaGetLastError(), "transposeTile launch") &&
             checkCuda(cudaDeviceSynchronize(), "transposeTile synchronize");
    }
    std::vector<float> output(count);
    if (ok) {
        ok = checkCuda(cudaMemcpy(output.data(), device_output, bytes, cudaMemcpyDeviceToHost),
                       "cudaMemcpy(output)");
    }
    if (ok) {
        for (int row = 0; row < kRows && ok; ++row) {
            for (int col = 0; col < kCols; ++col) {
                if (output[row * kCols + col] != input[col * kCols + row]) {
                    std::fprintf(stderr, "Transpose mismatch at (%d,%d).\n", row, col);
                    ok = false;
                    break;
                }
            }
        }
    }
    cudaFree(device_input);
    cudaFree(device_output);
    return ok ? 0 : 1;
}

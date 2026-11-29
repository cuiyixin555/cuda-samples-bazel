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

#include "transpose.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kTile = 32;
constexpr int kBlockRows = 8;
constexpr int kDimension = 256;
constexpr int kRepetitions = 20;

enum class KernelKind { Copy, Naive, Coalesced, Padded, Diagonal };

struct KernelInfo {
    KernelKind kind;
    const char *name;
};

constexpr KernelInfo kKernels[] = {
    {KernelKind::Copy, "copy baseline"},
    {KernelKind::Naive, "naive transpose"},
    {KernelKind::Coalesced, "shared transpose"},
    {KernelKind::Padded, "bank-conflict-free transpose"},
    {KernelKind::Diagonal, "diagonal shared transpose"},
};

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template <typename T>
struct DeviceBuffer {
    T *data = nullptr;
    explicit DeviceBuffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
};

__global__ void copyMatrix(float *output, const float *input, int width, int height) {
    const int x = blockIdx.x * kTile + threadIdx.x;
    const int y = blockIdx.y * kTile + threadIdx.y;
    for (int i = 0; i < kTile; i += kBlockRows) {
        output[(y + i) * width + x] = input[(y + i) * width + x];
    }
}

__global__ void transposeNaive(float *output, const float *input, int width, int height) {
    const int x = blockIdx.x * kTile + threadIdx.x;
    const int y = blockIdx.y * kTile + threadIdx.y;
    for (int i = 0; i < kTile; i += kBlockRows) {
        output[x * height + y + i] = input[(y + i) * width + x];
    }
}

__global__ void transposeCoalesced(float *output, const float *input, int width, int height) {
    __shared__ float tile[kTile][kTile];
    const int inputX = blockIdx.x * kTile + threadIdx.x;
    const int inputY = blockIdx.y * kTile + threadIdx.y;
    for (int i = 0; i < kTile; i += kBlockRows) {
        tile[threadIdx.y + i][threadIdx.x] = input[(inputY + i) * width + inputX];
    }
    __syncthreads();

    const int outputX = blockIdx.y * kTile + threadIdx.x;
    const int outputY = blockIdx.x * kTile + threadIdx.y;
    for (int i = 0; i < kTile; i += kBlockRows) {
        output[(outputY + i) * height + outputX] = tile[threadIdx.x][threadIdx.y + i];
    }
}

__global__ void transposePadded(float *output, const float *input, int width, int height) {
    __shared__ float tile[kTile][kTile + 1];
    const int inputX = blockIdx.x * kTile + threadIdx.x;
    const int inputY = blockIdx.y * kTile + threadIdx.y;
    for (int i = 0; i < kTile; i += kBlockRows) {
        tile[threadIdx.y + i][threadIdx.x] = input[(inputY + i) * width + inputX];
    }
    __syncthreads();

    const int outputX = blockIdx.y * kTile + threadIdx.x;
    const int outputY = blockIdx.x * kTile + threadIdx.y;
    for (int i = 0; i < kTile; i += kBlockRows) {
        output[(outputY + i) * height + outputX] = tile[threadIdx.x][threadIdx.y + i];
    }
}

__global__ void transposeDiagonal(float *output, const float *input, int width, int height) {
    __shared__ float tile[kTile][kTile + 1];
    const int blockY = blockIdx.x;
    const int blockX = (blockIdx.x + blockIdx.y) % gridDim.x;
    const int inputX = blockX * kTile + threadIdx.x;
    const int inputY = blockY * kTile + threadIdx.y;
    for (int i = 0; i < kTile; i += kBlockRows) {
        tile[threadIdx.y + i][threadIdx.x] = input[(inputY + i) * width + inputX];
    }
    __syncthreads();

    const int outputX = blockY * kTile + threadIdx.x;
    const int outputY = blockX * kTile + threadIdx.y;
    for (int i = 0; i < kTile; i += kBlockRows) {
        output[(outputY + i) * height + outputX] = tile[threadIdx.x][threadIdx.y + i];
    }
}

void launch(KernelKind kind, float *output, const float *input, int width, int height, dim3 grid, dim3 block) {
    switch (kind) {
        case KernelKind::Copy:
            copyMatrix<<<grid, block>>>(output, input, width, height);
            break;
        case KernelKind::Naive:
            transposeNaive<<<grid, block>>>(output, input, width, height);
            break;
        case KernelKind::Coalesced:
            transposeCoalesced<<<grid, block>>>(output, input, width, height);
            break;
        case KernelKind::Padded:
            transposePadded<<<grid, block>>>(output, input, width, height);
            break;
        case KernelKind::Diagonal:
            transposeDiagonal<<<grid, block>>>(output, input, width, height);
            break;
    }
    check(cudaGetLastError());
}

void runKernel(const KernelInfo &info, const std::vector<float> &input,
               const std::vector<float> &copyReference, const std::vector<float> &transposeReference,
               float *deviceInput, float *deviceOutput, size_t bytes, dim3 grid, dim3 block) {
    check(cudaMemset(deviceOutput, 0xff, bytes));
    launch(info.kind, deviceOutput, deviceInput, kDimension, kDimension, grid, block);
    check(cudaDeviceSynchronize());

    std::vector<float> output(input.size());
    check(cudaMemcpy(output.data(), deviceOutput, bytes, cudaMemcpyDeviceToHost));
    const std::vector<float> &reference =
        info.kind == KernelKind::Copy ? copyReference : transposeReference;
    if (output != reference) {
        throw std::runtime_error(std::string(info.name) + " output differs from CPU reference");
    }

    cudaEvent_t start = nullptr, stop = nullptr;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    launch(info.kind, deviceOutput, deviceInput, kDimension, kDimension, grid, block);
    check(cudaDeviceSynchronize());
    check(cudaEventRecord(start));
    for (int i = 0; i < kRepetitions; ++i) {
        launch(info.kind, deviceOutput, deviceInput, kDimension, kDimension, grid, block);
    }
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float elapsedMs = 0.0f;
    check(cudaEventElapsedTime(&elapsedMs, start, stop));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));

    const double averageMs = elapsedMs / kRepetitions;
    const double bandwidth = 2.0 * bytes / (averageMs * 1.0e6);
    std::printf("%-30s %.4f ms  %.2f GB/s  verified\n", info.name, averageMs, bandwidth);
}
}  // namespace

int runSample() {
    int deviceCount = 0;
    const cudaError_t deviceStatus = cudaGetDeviceCount(&deviceCount);
    if (deviceStatus == cudaErrorNoDevice || deviceStatus == cudaErrorInsufficientDriver ||
        (deviceStatus == cudaSuccess && deviceCount == 0)) {
        std::puts("SKIP: no usable CUDA device");
        return 77;
    }
    try {
        check(deviceStatus);
        const size_t count = static_cast<size_t>(kDimension) * kDimension;
        const size_t bytes = count * sizeof(float);
        std::vector<float> input(count), copyReference(count), transposeReference(count);
        for (int row = 0; row < kDimension; ++row) {
            for (int col = 0; col < kDimension; ++col) {
                const size_t source = static_cast<size_t>(row) * kDimension + col;
                input[source] = static_cast<float>(source);
                copyReference[source] = input[source];
                transposeReference[static_cast<size_t>(col) * kDimension + row] = input[source];
            }
        }

        DeviceBuffer<float> deviceInput(count);
        DeviceBuffer<float> deviceOutput(count);
        check(cudaMemcpy(deviceInput.data, input.data(), bytes, cudaMemcpyHostToDevice));
        const dim3 block(kTile, kBlockRows);
        const dim3 grid(kDimension / kTile, kDimension / kTile);
        for (const KernelInfo &info : kKernels) {
            runKernel(info, input, copyReference, transposeReference,
                      deviceInput.data, deviceOutput.data, bytes, grid, block);
        }
        std::puts("transpose: PASS");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "transpose: FAIL: %s\n", error.what());
        return 1;
    }
}

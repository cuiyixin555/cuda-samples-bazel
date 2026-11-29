/* Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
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

#include "large_kernel_parameter.h"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
constexpr int kTotalParams = 8000;
constexpr int kKernelParamLimit = 1024;
constexpr int kExcessParams = kTotalParams - kKernelParamLimit;
constexpr int kIterations = 100;

struct SmallParams {
    int values[kKernelParamLimit];
};

struct LargeParams {
    int values[kTotalParams];
};

__constant__ int excessParams[kExcessParams];

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template <typename T>
struct DeviceBuffer {
    T *data = nullptr;

    explicit DeviceBuffer(size_t count) {
        check(cudaMalloc(&data, count * sizeof(T)));
    }

    ~DeviceBuffer() { cudaFree(data); }
};

__global__ void kernelDefault(__grid_constant__ const SmallParams params, int *result) {
    int sum = 0;
    for (int i = 0; i < kKernelParamLimit; ++i) {
        sum += params.values[i];
    }
    for (int i = 0; i < kExcessParams; ++i) {
        sum += excessParams[i];
    }
    *result = sum;
}

__global__ void kernelLarge(__grid_constant__ const LargeParams params, int *result) {
    int sum = 0;
    for (int i = 0; i < kTotalParams; ++i) {
        sum += params.values[i];
    }
    *result = sum;
}

template <typename Launch>
double averageMicroseconds(Launch launch) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kIterations; ++i) {
        launch();
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(end - start).count() / kIterations;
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
        SmallParams small{};
        LargeParams large{};
        std::array<int, kExcessParams> copied{};
        int expected = 0;
        for (int i = 0; i < kTotalParams; ++i) {
            const int value = i & 0xff;
            large.values[i] = value;
            expected += value;
            if (i < kKernelParamLimit) {
                small.values[i] = value;
            } else {
                copied[i - kKernelParamLimit] = value;
            }
        }

        DeviceBuffer<int> result(1);
        check(cudaMemcpyToSymbol(excessParams, copied.data(), sizeof(copied)));
        kernelDefault<<<1, 1>>>(small, result.data);
        check(cudaGetLastError());
        int observed = 0;
        check(cudaMemcpy(&observed, result.data, sizeof(observed), cudaMemcpyDeviceToHost));
        if (observed != expected) {
            throw std::runtime_error("4 KiB parameter path produced an incorrect sum");
        }

        kernelLarge<<<1, 1>>>(large, result.data);
        check(cudaGetLastError());
        check(cudaMemcpy(&observed, result.data, sizeof(observed), cudaMemcpyDeviceToHost));
        if (observed != expected) {
            throw std::runtime_error("large parameter path produced an incorrect sum");
        }

        const double defaultUs = averageMicroseconds([&] {
            check(cudaMemcpyToSymbol(excessParams, copied.data(), sizeof(copied)));
            kernelDefault<<<1, 1>>>(small, result.data);
        });
        const double largeUs = averageMicroseconds([&] {
            kernelLarge<<<1, 1>>>(large, result.data);
        });

        std::printf("4 KiB parameter + constant-memory copy: %.3f us/iteration\n", defaultUs);
        std::printf("32,000-byte grid-constant parameter: %.3f us/iteration\n", largeUs);
        std::puts("LargeKernelParameter: PASS");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "LargeKernelParameter: FAIL: %s\n", error.what());
        return 1;
    }
}

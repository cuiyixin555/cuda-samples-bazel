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

#include "aligned_types.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
constexpr int kElementCount = 32768;
constexpr int kIterations = 8;

template <int Words>
struct WordsUnaligned {
    std::uint32_t values[Words];
};

template <int Words, int Alignment>
struct alignas(Alignment) WordsAligned {
    std::uint32_t values[Words];
};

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

template <typename T>
__global__ void copyElements(T *output, const T *input, size_t count) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = index; i < count; i += stride) {
        output[i] = input[i];
    }
}

template <typename T>
bool runType(const char *name) {
    static_assert(std::is_trivially_copyable_v<T>);
    std::vector<T> input(kElementCount);
    std::vector<T> output(kElementCount);
    auto *inputBytes = reinterpret_cast<unsigned char *>(input.data());
    for (size_t i = 0; i < input.size() * sizeof(T); ++i) {
        inputBytes[i] = static_cast<unsigned char>((i * 37 + 11) & 0xff);
    }
    std::memset(output.data(), 0, output.size() * sizeof(T));

    DeviceBuffer<T> deviceInput(input.size());
    DeviceBuffer<T> deviceOutput(output.size());
    check(cudaMemcpy(deviceInput.data, input.data(), input.size() * sizeof(T), cudaMemcpyHostToDevice));

    copyElements<<<128, 256>>>(deviceOutput.data, deviceInput.data, input.size());
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(output.data(), deviceOutput.data, output.size() * sizeof(T), cudaMemcpyDeviceToHost));
    if (std::memcmp(input.data(), output.data(), input.size() * sizeof(T)) != 0) {
        throw std::runtime_error(std::string(name) + " copy mismatch");
    }

    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kIterations; ++i) {
        copyElements<<<128, 256>>>(deviceOutput.data, deviceInput.data, input.size());
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    const auto end = std::chrono::steady_clock::now();
    const double microseconds =
        std::chrono::duration<double, std::micro>(end - start).count() / kIterations;
    const double bytes = static_cast<double>(input.size() * sizeof(T));
    const double gigabytesPerSecond = 2.0 * bytes / (microseconds * 1.0e3);
    std::printf("%-20s size=%2zu align=%2zu throughput=%.2f GB/s\n",
                name, sizeof(T), alignof(T), gigabytesPerSecond);

    return true;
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
        runType<std::uint8_t>("uint8");
        runType<std::uint16_t>("uint16");
        runType<WordsUnaligned<1>>("word1 unaligned");
        runType<WordsAligned<1, 4>>("word1 align4");
        runType<WordsUnaligned<2>>("word2 unaligned");
        runType<WordsAligned<2, 8>>("word2 align8");
        runType<WordsUnaligned<3>>("word3 unaligned");
        runType<WordsAligned<3, 16>>("word3 align16");
        runType<WordsUnaligned<4>>("word4 unaligned");
        runType<WordsAligned<4, 16>>("word4 align16");
        runType<WordsAligned<8, 16>>("word8 align16");
        std::puts("alignedTypes: PASS");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "alignedTypes: FAIL: %s\n", error.what());
        return 1;
    }
}

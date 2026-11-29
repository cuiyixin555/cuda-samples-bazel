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

#include "unified_memory_perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kDimension = 64;
constexpr int kTile = 16;
constexpr float kTolerance = 2.0e-4f;

enum class MemoryMode {
    ManagedHints,
    ManagedHintsAsync,
    ManagedNoHints,
    ZeroCopy,
    PageableSync,
    PageableAsync,
    PinnedSync,
    PinnedAsync
};

struct ModeInfo {
    MemoryMode mode;
    const char *name;
};

constexpr ModeInfo kModes[] = {
    {MemoryMode::ManagedHints, "managed with synchronous hints"},
    {MemoryMode::ManagedHintsAsync, "managed with asynchronous hints"},
    {MemoryMode::ManagedNoHints, "managed without hints"},
    {MemoryMode::ZeroCopy, "mapped zero-copy host memory"},
    {MemoryMode::PageableSync, "pageable host + synchronous copy"},
    {MemoryMode::PageableAsync, "pageable host + asynchronous copy"},
    {MemoryMode::PinnedSync, "pinned host + synchronous copy"},
    {MemoryMode::PinnedAsync, "pinned host + asynchronous copy"},
};

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

void prefetch(const void *pointer, size_t bytes, cudaMemLocation location,
              cudaStream_t stream, const char *description) {
    const cudaError_t status = cudaMemPrefetchAsync(pointer, bytes, location, 0, stream);
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(description) + ": " + cudaGetErrorString(status));
    }
}

struct Stream {
    cudaStream_t value = nullptr;

    Stream() { check(cudaStreamCreate(&value)); }
    ~Stream() {
        if (value) {
            cudaStreamDestroy(value);
        }
    }
};

struct MatrixStorage {
    float *hostA = nullptr;
    float *hostB = nullptr;
    float *hostC = nullptr;
    float *deviceA = nullptr;
    float *deviceB = nullptr;
    float *deviceC = nullptr;
    bool managed = false;
    bool mapped = false;
    bool pinned = false;

    ~MatrixStorage() {
        if (managed) {
            if (hostA) cudaFree(hostA);
            if (hostB) cudaFree(hostB);
            if (hostC) cudaFree(hostC);
        } else if (mapped || pinned) {
            if (hostA) cudaFreeHost(hostA);
            if (hostB) cudaFreeHost(hostB);
            if (hostC) cudaFreeHost(hostC);
            if (!mapped) {
                if (deviceA) cudaFree(deviceA);
                if (deviceB) cudaFree(deviceB);
                if (deviceC) cudaFree(deviceC);
            }
        } else {
            std::free(hostA);
            std::free(hostB);
            std::free(hostC);
            if (deviceA) cudaFree(deviceA);
            if (deviceB) cudaFree(deviceB);
            if (deviceC) cudaFree(deviceC);
        }
    }
};

__global__ void matrixMultiply(const float *a, const float *b, float *c, int dimension) {
    __shared__ float tileA[kTile][kTile];
    __shared__ float tileB[kTile][kTile];
    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;
    float sum = 0.0f;
    for (int base = 0; base < dimension; base += kTile) {
        tileA[threadIdx.y][threadIdx.x] = a[row * dimension + base + threadIdx.x];
        tileB[threadIdx.y][threadIdx.x] = b[(base + threadIdx.y) * dimension + col];
        __syncthreads();
        for (int k = 0; k < kTile; ++k) {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }
        __syncthreads();
    }
    c[row * dimension + col] = sum;
}

void allocateStorage(MatrixStorage &storage, MemoryMode mode, size_t bytes, bool concurrentManagedAccess) {
    if (mode == MemoryMode::ManagedHints || mode == MemoryMode::ManagedHintsAsync ||
        mode == MemoryMode::ManagedNoHints) {
        storage.managed = true;
        const unsigned int flags =
            !concurrentManagedAccess && mode != MemoryMode::ManagedNoHints ? cudaMemAttachHost : cudaMemAttachGlobal;
        check(cudaMallocManaged(&storage.hostA, bytes, flags));
        check(cudaMallocManaged(&storage.hostB, bytes, flags));
        check(cudaMallocManaged(&storage.hostC, bytes, flags));
        storage.deviceA = storage.hostA;
        storage.deviceB = storage.hostB;
        storage.deviceC = storage.hostC;
        return;
    }

    if (mode == MemoryMode::ZeroCopy) {
        storage.mapped = true;
        check(cudaHostAlloc(&storage.hostA, bytes, cudaHostAllocMapped));
        check(cudaHostAlloc(&storage.hostB, bytes, cudaHostAllocMapped));
        check(cudaHostAlloc(&storage.hostC, bytes, cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(&storage.deviceA, storage.hostA, 0));
        check(cudaHostGetDevicePointer(&storage.deviceB, storage.hostB, 0));
        check(cudaHostGetDevicePointer(&storage.deviceC, storage.hostC, 0));
        return;
    }

    storage.pinned = mode == MemoryMode::PinnedSync || mode == MemoryMode::PinnedAsync;
    if (storage.pinned) {
        check(cudaHostAlloc(&storage.hostA, bytes, cudaHostAllocDefault));
        check(cudaHostAlloc(&storage.hostB, bytes, cudaHostAllocDefault));
        check(cudaHostAlloc(&storage.hostC, bytes, cudaHostAllocDefault));
    } else {
        storage.hostA = static_cast<float *>(std::malloc(bytes));
        storage.hostB = static_cast<float *>(std::malloc(bytes));
        storage.hostC = static_cast<float *>(std::malloc(bytes));
        if (!storage.hostA || !storage.hostB || !storage.hostC) {
            throw std::bad_alloc();
        }
    }
    check(cudaMalloc(&storage.deviceA, bytes));
    check(cudaMalloc(&storage.deviceB, bytes));
    check(cudaMalloc(&storage.deviceC, bytes));
}

bool isAsync(MemoryMode mode) {
    return mode == MemoryMode::ManagedHintsAsync || mode == MemoryMode::PageableAsync ||
           mode == MemoryMode::PinnedAsync;
}

void verify(const float *actual, const std::vector<float> &expected, const char *name) {
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::fabs(actual[i] - expected[i]) > kTolerance) {
            throw std::runtime_error(std::string(name) + " matrix result mismatch at element " +
                                     std::to_string(i));
        }
    }
}

void runMode(const ModeInfo &info, int device, const cudaDeviceProp &properties,
             const std::vector<float> &a, const std::vector<float> &b,
             const std::vector<float> &expected) {
    constexpr size_t bytes = static_cast<size_t>(kDimension) * kDimension * sizeof(float);
    MatrixStorage storage;
    allocateStorage(storage, info.mode, bytes, properties.concurrentManagedAccess);
    std::copy(a.begin(), a.end(), storage.hostA);
    std::copy(b.begin(), b.end(), storage.hostB);
    std::fill(storage.hostC, storage.hostC + a.size(), 0.0f);
    Stream stream;

    const bool managedHints = info.mode == MemoryMode::ManagedHints ||
                              info.mode == MemoryMode::ManagedHintsAsync;
    const bool copied = info.mode == MemoryMode::PageableSync ||
                        info.mode == MemoryMode::PageableAsync ||
                        info.mode == MemoryMode::PinnedSync ||
                        info.mode == MemoryMode::PinnedAsync;
    const bool asynchronous = isAsync(info.mode);
    const auto start = std::chrono::steady_clock::now();

    if (managedHints) {
        if (properties.concurrentManagedAccess) {
            cudaMemLocation deviceLocation{};
            deviceLocation.type = cudaMemLocationTypeDevice;
            deviceLocation.id = device;
            prefetch(storage.deviceA, bytes, deviceLocation, stream.value, "prefetch A to GPU");
            prefetch(storage.deviceB, bytes, deviceLocation, stream.value, "prefetch B to GPU");
            prefetch(storage.deviceC, bytes, deviceLocation, stream.value, "prefetch C to GPU");
        } else {
            check(cudaStreamAttachMemAsync(stream.value, storage.deviceA, 0, cudaMemAttachGlobal));
            check(cudaStreamAttachMemAsync(stream.value, storage.deviceB, 0, cudaMemAttachGlobal));
            check(cudaStreamAttachMemAsync(stream.value, storage.deviceC, 0, cudaMemAttachGlobal));
        }
        if (info.mode == MemoryMode::ManagedHints) {
            check(cudaStreamSynchronize(stream.value));
        }
    }
    if (copied) {
        if (asynchronous) {
            check(cudaMemcpyAsync(storage.deviceA, storage.hostA, bytes, cudaMemcpyHostToDevice, stream.value));
            check(cudaMemcpyAsync(storage.deviceB, storage.hostB, bytes, cudaMemcpyHostToDevice, stream.value));
        } else {
            check(cudaMemcpy(storage.deviceA, storage.hostA, bytes, cudaMemcpyHostToDevice));
            check(cudaMemcpy(storage.deviceB, storage.hostB, bytes, cudaMemcpyHostToDevice));
        }
    }

    const dim3 block(kTile, kTile);
    const dim3 grid(kDimension / kTile, kDimension / kTile);
    matrixMultiply<<<grid, block, 0, stream.value>>>(
        storage.deviceA, storage.deviceB, storage.deviceC, kDimension);
    check(cudaGetLastError());

    if (copied) {
        if (asynchronous) {
            check(cudaMemcpyAsync(storage.hostC, storage.deviceC, bytes, cudaMemcpyDeviceToHost, stream.value));
        } else {
            check(cudaStreamSynchronize(stream.value));
            check(cudaMemcpy(storage.hostC, storage.deviceC, bytes, cudaMemcpyDeviceToHost));
        }
    } else if (managedHints) {
        if (properties.concurrentManagedAccess) {
            cudaMemLocation hostLocation{};
            hostLocation.type = cudaMemLocationTypeHost;
            prefetch(storage.deviceC, bytes, hostLocation, stream.value, "prefetch C to CPU");
        } else {
            check(cudaStreamAttachMemAsync(stream.value, storage.deviceA, 0, cudaMemAttachHost));
            check(cudaStreamAttachMemAsync(stream.value, storage.deviceB, 0, cudaMemAttachHost));
            check(cudaStreamAttachMemAsync(stream.value, storage.deviceC, 0, cudaMemAttachHost));
        }
    }
    check(cudaStreamSynchronize(stream.value));
    const auto end = std::chrono::steady_clock::now();

    verify(storage.hostC, expected, info.name);
    const double elapsedMs = std::chrono::duration<double, std::milli>(end - start).count();
    std::printf("%-38s %8.3f ms  verified\n", info.name, elapsedMs);
}
}  // namespace

int runSample() {
    const cudaError_t flagStatus = cudaSetDeviceFlags(cudaDeviceMapHost);
    if (flagStatus != cudaSuccess && flagStatus != cudaErrorSetOnActiveProcess) {
        std::fprintf(stderr, "UnifiedMemoryPerf: %s\n", cudaGetErrorString(flagStatus));
        return 1;
    }

    int deviceCount = 0;
    const cudaError_t deviceStatus = cudaGetDeviceCount(&deviceCount);
    if (deviceStatus == cudaErrorNoDevice || deviceStatus == cudaErrorInsufficientDriver ||
        (deviceStatus == cudaSuccess && deviceCount == 0)) {
        std::puts("SKIP: no usable CUDA device");
        return 77;
    }
    if (deviceStatus != cudaSuccess) {
        std::fprintf(stderr, "UnifiedMemoryPerf: %s\n", cudaGetErrorString(deviceStatus));
        return 1;
    }

    try {
        int device = 0;
        check(cudaGetDevice(&device));
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, device));
        if (!properties.managedMemory || !properties.canMapHostMemory) {
            std::puts("SKIP: device must support managed memory and mapped host memory");
            return 77;
        }
        std::printf("Using CUDA device %d: %s (concurrent managed access: %d)\n",
                    device, properties.name, properties.concurrentManagedAccess);

        const size_t count = static_cast<size_t>(kDimension) * kDimension;
        std::vector<float> a(count), b(count), expected(count, 0.0f);
        for (int row = 0; row < kDimension; ++row) {
            for (int col = 0; col < kDimension; ++col) {
                const size_t index = static_cast<size_t>(row) * kDimension + col;
                a[index] = static_cast<float>((row * 3 + col * 5) % 17 - 8) * 0.125f;
                b[index] = static_cast<float>((row * 7 - col * 2) % 19) * 0.0625f;
            }
        }
        for (int row = 0; row < kDimension; ++row) {
            for (int col = 0; col < kDimension; ++col) {
                double sum = 0.0;
                for (int k = 0; k < kDimension; ++k) {
                    sum += static_cast<double>(a[static_cast<size_t>(row) * kDimension + k]) *
                           b[static_cast<size_t>(k) * kDimension + col];
                }
                expected[static_cast<size_t>(row) * kDimension + col] = static_cast<float>(sum);
            }
        }

        for (const ModeInfo &mode : kModes) {
            runMode(mode, device, properties, a, b, expected);
        }
        std::puts("UnifiedMemoryPerf: PASS");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "UnifiedMemoryPerf: FAIL: %s\n", error.what());
        return 1;
    }
}

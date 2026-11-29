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

#include "newdelete.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <new>
#include <vector>

namespace {
template <typename T>
class Container {
public:
    __device__ virtual ~Container() {}
    __device__ virtual void push(T value) = 0;
    __device__ virtual bool pop(T &value) = 0;
};

template <typename T>
class Vector final : public Container<T> {
public:
    __device__ explicit Vector(int capacity) : top_(0), capacity_(capacity), data_(new T[capacity]) {}
    __device__ Vector(int capacity, T *buffer) : top_(0), capacity_(capacity), data_(new (buffer) T[capacity]) {}
    __device__ ~Vector() override { if (data_) delete[] data_; }

    __device__ void push(T value) override
    {
        const int index = atomicAdd(&top_, 1);
        if (index < capacity_) data_[index] = value;
    }

    __device__ bool pop(T &value) override
    {
        while (true) {
            const int observed = atomicAdd(&top_, 0);
            if (observed == 0) return false;
            if (atomicCAS(&top_, observed, observed - 1) == observed) {
                value = data_[observed - 1];
                return true;
            }
        }
    }

private:
    int top_;
    int capacity_;
    T *data_;
};

struct Complex {
    int a;
    int b;
    float c;
    float d;
};

template <typename T>
class PlacementVector {
public:
    __device__ PlacementVector(int capacity, T *buffer) : top_(0), capacity_(capacity), data_(buffer) {}

    __device__ void push(T value)
    {
        const int index = atomicAdd(&top_, 1);
        if (index < capacity_) data_[index] = value;
    }

    __device__ bool pop(T &value)
    {
        while (true) {
            const int observed = atomicAdd(&top_, 0);
            if (observed == 0) return false;
            if (atomicCAS(&top_, observed, observed - 1) == observed) {
                value = data_[observed - 1];
                return true;
            }
        }
    }

private:
    int top_;
    int capacity_;
    T *data_;
};

__global__ void createVector(Container<int> **container, int capacity)
{
    if (threadIdx.x == 0) *container = new Vector<int>(capacity);
}

__global__ void fillVector(Container<int> **container)
{
    if (threadIdx.x == 0) (*container)->push(blockIdx.x);
}

__global__ void drainVector(Container<int> **container, int *output, int count)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    int value = -1;
    if ((*container)->pop(value)) output[index] = value;
    else output[index] = -1;
}

__global__ void deleteVector(Container<int> **container)
{
    if (threadIdx.x == 0) delete *container;
}

__global__ void placementVector(int *output)
{
    __shared__ __align__(8) unsigned char storage[sizeof(PlacementVector<int>)];
    __shared__ __align__(8) int values[512];
    __shared__ PlacementVector<int> *vector;
    if (threadIdx.x == 0) vector = new (storage) PlacementVector<int>(512, values);
    __syncthreads();
    if ((threadIdx.x & 1) == 0) vector->push(threadIdx.x >> 1);
    __syncthreads();
    int value = -1;
    output[threadIdx.x] = vector->pop(value) ? value : -1;
}

__global__ void placementComplex(int *output)
{
    __shared__ __align__(8) unsigned char storage[sizeof(PlacementVector<Complex>)];
    __shared__ __align__(8) Complex values[512];
    __shared__ PlacementVector<Complex> *vector;
    if (threadIdx.x == 0) vector = new (storage) PlacementVector<Complex>(512, values);
    __syncthreads();
    if ((threadIdx.x & 1) == 0) {
        const int id = threadIdx.x >> 1;
        vector->push(Complex{id,
                             static_cast<int>(blockIdx.x),
                             id / 1024.0f,
                             blockIdx.x / static_cast<float>(gridDim.x)});
    }
    __syncthreads();
    Complex value{};
    output[threadIdx.x] = vector->pop(value) ? value.a : -1;
}

bool checkValues(int *deviceOutput, int count, int expectedCount)
{
    std::vector<int> values(count);
    cudaError_t status = cudaMemcpy(values.data(), deviceOutput, count * sizeof(int), cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) {
        std::fprintf(stderr, "copy results: %s\n", cudaGetErrorString(status));
        return false;
    }
    std::sort(values.begin(), values.end());
    for (int i = 0; i < expectedCount; ++i)     if (values[count - expectedCount + i] != i) {
        std::fprintf(stderr,
                     "expected sorted value %d at %d, found %d\n",
                     i,
                     count - expectedCount + i,
                     values[count - expectedCount + i]);
        return false;
    }
    return std::all_of(values.begin(), values.begin() + count - expectedCount, [](int v) { return v == -1; });
}

bool checkCuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return false;
}
}  // namespace

int runNewDeleteSample()
{
    constexpr int blocks = 64;
    constexpr int threads = 128;
    constexpr int count = blocks * threads;
    if (!checkCuda(cudaSetDevice(0), "select device")) return 1;
    if (!checkCuda(cudaDeviceSetLimit(cudaLimitMallocHeapSize, 64 * 1024 * 1024), "set device heap")) return 1;

    Container<int> **container = nullptr;
    int *output = nullptr;
    if (!checkCuda(cudaMalloc(&container, sizeof(*container)), "allocate container handle") ||
        !checkCuda(cudaMalloc(&output, count * sizeof(int)), "allocate output")) return 1;

    createVector<<<1, 1>>>(container, blocks);
    if (!checkCuda(cudaGetLastError(), "launch device allocation") ||
        !checkCuda(cudaDeviceSynchronize(), "complete device allocation")) return 1;
    fillVector<<<blocks, 1>>>(container);
    if (!checkCuda(cudaGetLastError(), "launch device fill") ||
        !checkCuda(cudaDeviceSynchronize(), "complete device fill")) return 1;
    drainVector<<<blocks, threads>>>(container, output, count);
    if (!checkCuda(cudaGetLastError(), "launch device consume") ||
        !checkCuda(cudaDeviceSynchronize(), "complete device consume")) return 1;
    deleteVector<<<1, 1>>>(container);
    if (!checkCuda(cudaGetLastError(), "launch device delete") ||
        !checkCuda(cudaDeviceSynchronize(), "complete device delete")) return 1;
    const bool heapOk = checkValues(output, count, blocks);
    std::printf("Device heap allocation and polymorphic container: %s\n", heapOk ? "PASS" : "FAIL");

    bool placementOk = true;
    for (int kernel = 0; kernel < 2; ++kernel) {
        if (kernel == 0) {
            placementVector<<<1, 1024>>>(output);
        } else {
            placementComplex<<<1, 1024>>>(output);
        }
        if (!checkCuda(cudaGetLastError(), "launch placement-new test") ||
            !checkCuda(cudaDeviceSynchronize(), "complete placement-new test") ||
            !checkValues(output, 1024, 512)) {
            placementOk = false;
        }
    }
    std::printf("Shared-memory placement new (integer and custom element): %s\n", placementOk ? "PASS" : "FAIL");

    cudaFree(output);
    cudaFree(container);
    return heapOk && placementOk ? 0 : 1;
}

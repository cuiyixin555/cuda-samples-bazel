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

#include "cudaCompressibleMemory.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr size_t kVectorCount = 1U << 18;
constexpr float kScale = 1.5f;
constexpr float kExpected = 2.5f;

struct Allocation;
void release(Allocation &allocation);

struct Allocation {
    CUdeviceptr address = 0;
    CUmemGenericAllocationHandle handle = 0;
    size_t mappedSize = 0;

    Allocation() = default;
    Allocation(const Allocation &) = delete;
    Allocation &operator=(const Allocation &) = delete;
    Allocation(Allocation &&other) noexcept
        : address(other.address), handle(other.handle), mappedSize(other.mappedSize)
    {
        other.address = 0;
        other.handle = 0;
        other.mappedSize = 0;
    }
    ~Allocation() { release(*this); }
};

std::string driverError(CUresult status)
{
    const char *name = nullptr;
    const char *description = nullptr;
    cuGetErrorName(status, &name);
    cuGetErrorString(status, &description);
    return std::string(name ? name : "CUDA driver error") + ": " +
           (description ? description : "unknown failure");
}

void checkDriver(CUresult status, const char *operation)
{
    if (status != CUDA_SUCCESS) throw std::runtime_error(std::string(operation) + ": " + driverError(status));
}

void checkRuntime(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void release(Allocation &allocation)
{
    if (allocation.address) {
        cuMemUnmap(allocation.address, allocation.mappedSize);
        cuMemAddressFree(allocation.address, allocation.mappedSize);
    }
    if (allocation.handle) cuMemRelease(allocation.handle);
    allocation.address = 0;
    allocation.handle = 0;
    allocation.mappedSize = 0;
}

Allocation allocate(size_t bytes, CUdevice device, bool compressible)
{
    CUmemAllocationProp properties{};
    properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    properties.location.id = device;
    if (compressible) properties.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;

    size_t granularity = 0;
    checkDriver(cuMemGetAllocationGranularity(&granularity, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                "query allocation granularity");
    const size_t size = ((bytes + granularity - 1) / granularity) * granularity;
    Allocation allocation{};
    allocation.mappedSize = size;
    checkDriver(cuMemAddressReserve(&allocation.address, size, granularity, 0, 0), "reserve virtual address");
    checkDriver(cuMemCreate(&allocation.handle, size, &properties, 0), "create VMM allocation");
    checkDriver(cuMemMap(allocation.address, size, 0, allocation.handle, 0), "map VMM allocation");

    CUmemAccessDesc access{};
    access.location = properties.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    checkDriver(cuMemSetAccess(allocation.address, size, &access, 1), "set VMM access");
    return allocation;
}

__global__ void initialize(float4 *x, float4 *y, size_t count)
{
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        x[i] = make_float4(1, 1, 1, 1);
        y[i] = make_float4(1, 1, 1, 1);
    }
}

__global__ void saxpy(float4 *x, float4 *y, float4 *z, size_t count, float scale)
{
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float4 a = x[i];
        const float4 b = y[i];
        z[i] = make_float4(scale * a.x + b.x,
                           scale * a.y + b.y,
                           scale * a.z + b.z,
                           scale * a.w + b.w);
    }
}

void runCase(CUdevice device, bool compressed)
{
    const size_t bytes = kVectorCount * sizeof(float4);
    Allocation x = allocate(bytes, device, compressed);
    Allocation y = allocate(bytes, device, compressed);
    Allocation z = allocate(bytes, device, compressed);

    const unsigned threads = 256;
    const unsigned blocks = (kVectorCount + threads - 1) / threads;
    initialize<<<blocks, threads>>>((float4 *)x.address, (float4 *)y.address, kVectorCount);
    checkRuntime(cudaGetLastError(), "launch initialization");
    saxpy<<<blocks, threads>>>((float4 *)x.address, (float4 *)y.address, (float4 *)z.address, kVectorCount, kScale);
    checkRuntime(cudaGetLastError(), "launch SAXPY");
    checkRuntime(cudaDeviceSynchronize(), "complete SAXPY");

    std::vector<float4> result(kVectorCount);
    checkRuntime(cudaMemcpy(result.data(),
                            reinterpret_cast<const void *>(z.address),
                            bytes,
                            cudaMemcpyDeviceToHost),
                 "copy result to host");
    for (const float4 value : result) {
        if (value.x != kExpected || value.y != kExpected || value.z != kExpected || value.w != kExpected) {
            release(z);
            release(y);
            release(x);
            throw std::runtime_error("SAXPY result validation failed");
        }
    }
    std::printf("PASS: %s allocation SAXPY (%zu float4 values)\n",
                compressed ? "generic-compression" : "ordinary VMM",
                kVectorCount);
    release(z);
    release(y);
    release(x);
}
}  // namespace

int runCudaCompressibleMemorySample()
{
    int deviceCount = 0;
    cudaError_t runtimeStatus = cudaGetDeviceCount(&deviceCount);
    if (runtimeStatus == cudaErrorNoDevice || (runtimeStatus == cudaSuccess && deviceCount == 0)) {
        std::fprintf(stderr, "SKIP: no CUDA device is present\n");
        return 77;
    }
    if (runtimeStatus != cudaSuccess) {
        std::fprintf(stderr, "No CUDA device is available: %s\n", cudaGetErrorString(runtimeStatus));
        return 1;
    }

    try {
        checkRuntime(cudaSetDevice(0), "select device");
        checkDriver(cuInit(0), "initialize driver");
        CUdevice device = 0;
        checkDriver(cuCtxGetDevice(&device), "get current device");

        int vmmSupported = 0;
        int compressionSupported = 0;
        checkDriver(cuDeviceGetAttribute(&vmmSupported, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, device),
                    "query VMM support");
        checkDriver(cuDeviceGetAttribute(&compressionSupported,
                                         CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,
                                         device),
                    "query compression support");
        if (!vmmSupported || !compressionSupported) {
            std::fprintf(stderr, "SKIP: device %d does not support VMM and generic memory compression\n", device);
            return 77;
        }

        runCase(device, true);
        runCase(device, false);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "cudaCompressibleMemory: %s\n", error.what());
        return 1;
    }
}

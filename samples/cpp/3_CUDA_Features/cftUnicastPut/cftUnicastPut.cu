/* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

/* Capability gate for NVIDIA's CFT unicast logical-endpoint sample. */
#include "cftUnicastPut.h"

#include <cuda_runtime.h>
#include <cstdio>

#if CUDART_VERSION >= 13040
#include <cuda.h>

static bool cftUnsupported(CUresult status)
{
    return status == CUDA_ERROR_NOT_SUPPORTED || status == CUDA_ERROR_INVALID_VALUE;
}

int runCftUnicastPut()
{
    int deviceCount = 0;
    cudaError_t runtimeStatus = cudaGetDeviceCount(&deviceCount);
    if (runtimeStatus == cudaErrorNoDevice || (runtimeStatus == cudaSuccess && deviceCount < 2)) {
        std::fprintf(stderr,
                     "SKIP 77: CFT unicast requires at least two visible GPUs; found %d\n", deviceCount);
        return 77;
    }
    if (runtimeStatus != cudaSuccess) {
        std::fprintf(stderr, "CUDA device query failed: %s\n", cudaGetErrorString(runtimeStatus));
        return 1;
    }
    if (cuInit(0) != CUDA_SUCCESS) {
        std::fprintf(stderr, "CFT driver initialization failed\n");
        return 1;
    }
    for (int ordinal = 0; ordinal < deviceCount; ++ordinal) {
        cudaDeviceProp properties{};
        runtimeStatus = cudaGetDeviceProperties(&properties, ordinal);
        if (runtimeStatus != cudaSuccess) {
            std::fprintf(stderr, "GPU %d query failed: %s\n", ordinal, cudaGetErrorString(runtimeStatus));
            return 1;
        }
        if (properties.major < 10) {
            std::fprintf(stderr, "SKIP 77: GPU %d compute capability %d.%d is below CFT's 10.0 minimum\n",
                         ordinal, properties.major, properties.minor);
            return 77;
        }
        CUdevice device{};
        if (cuDeviceGet(&device, ordinal) != CUDA_SUCCESS) return 1;
        const CUdevice_attribute required[] = {
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_SUPPORTED,
            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
        };
        for (CUdevice_attribute attribute : required) {
            int supported = 0;
            CUresult status = cuDeviceGetAttribute(&supported, attribute, device);
            if (status != CUDA_SUCCESS) {
                if (cftUnsupported(status)) {
                    std::fprintf(stderr, "SKIP 77: GPU %d lacks CFT logical-endpoint/fabric support\n", ordinal);
                    return 77;
                }
                std::fprintf(stderr, "CFT capability query failed (%d)\n", static_cast<int>(status));
                return 1;
            }
            if (!supported) {
                std::fprintf(stderr, "SKIP 77: GPU %d does not support CFT logical endpoints/fabric memory\n", ordinal);
                return 77;
            }
        }
    }
    std::fprintf(stderr,
                 "CFT hardware prerequisites are present, but this standalone target does not implement "
                 "the upstream MPI/fabric-handle exchange path; refusing to report a false PASS\n");
    return 1;
}
#else
int runCftUnicastPut()
{
    int deviceCount = 0;
    const cudaError_t status = cudaGetDeviceCount(&deviceCount);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && deviceCount < 2)) {
        std::fprintf(stderr, "SKIP 77: CFT requires two visible GPUs; found %d\n", deviceCount);
        return 77;
    }
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA device query failed: %s\n", cudaGetErrorString(status));
        return 1;
    }
    std::fprintf(stderr,
                 "SKIP 77: CFT APIs/PTX require CUDA 13.4 or newer; this binary was built with CUDA %d.%d\n",
                 CUDART_VERSION / 1000, (CUDART_VERSION % 1000) / 10);
    return 77;
}
#endif

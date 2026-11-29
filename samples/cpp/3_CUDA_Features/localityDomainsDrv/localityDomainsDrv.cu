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

/* Adapted from NVIDIA's localityDomainsDrv Driver API sample. */
#include "localityDomainsDrv.h"

#include <cuda.h>
#include <cstdio>
#include <vector>

#if CUDA_VERSION >= 13040
static bool driverUnsupported(CUresult result)
{
    return result == CUDA_ERROR_NOT_SUPPORTED || result == CUDA_ERROR_INVALID_VALUE;
}

int runLocalityDomainsDriver()
{
    CUresult result = cuInit(0);
    if (result != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuInit failed (%d)\n", static_cast<int>(result));
        return 1;
    }
    int count = 0;
    result = cuDeviceGetCount(&count);
    if (result == CUDA_SUCCESS && count == 0) {
        std::fprintf(stderr, "SKIP 77: no CUDA device is available\n");
        return 77;
    }
    if (result != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuDeviceGetCount failed (%d)\n", static_cast<int>(result));
        return 1;
    }
    CUdevice device{};
    if ((result = cuDeviceGet(&device, 0)) != CUDA_SUCCESS) return 1;
    int domains = 0, smsPerDomain = 0;
    result = cuDeviceGetAttribute(&domains, CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, device);
    if (result != CUDA_SUCCESS) {
        if (driverUnsupported(result)) {
            std::fprintf(stderr, "SKIP 77: driver/device does not support locality domains\n");
            return 77;
        }
        std::fprintf(stderr, "locality-domain query failed (%d)\n", static_cast<int>(result));
        return 1;
    }
    if (domains <= 0) {
        std::fprintf(stderr, "SKIP 77: device reports no locality domains\n");
        return 77;
    }
    if ((result = cuDeviceGetAttribute(&smsPerDomain, CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT, device)) != CUDA_SUCCESS) {
        std::fprintf(stderr, "locality-domain SM query failed (%d)\n", static_cast<int>(result));
        return driverUnsupported(result) ? 77 : 1;
    }
    std::printf("CUDA Driver API locality domains: %d domains, %d SMs/domain\n", domains, smsPerDomain);
    CUctxCreateParams contextParams{};
    CUcontext context{};
    if ((result = cuCtxCreate(&context, &contextParams, 0, device)) != CUDA_SUCCESS) {
        std::fprintf(stderr, "context creation failed (%d)\n", static_cast<int>(result));
        return 1;
    }

    std::vector<CUgreenCtx> greenContexts(domains, nullptr);
    std::vector<CUstream> streams(domains, nullptr);
    std::vector<CUdeviceptr> ptrs(domains, 0);
    size_t granularity = 0;
    size_t allocationSize = 0;
    CUdeviceptr base = 0;
    int contextsCreated = 0, streamsCreated = 0, mappings = 0;
    CUdevResource smResource{}, remainder{};
    result = cuDeviceGetDevResource(device, &smResource, CU_DEV_RESOURCE_TYPE_SM);
    std::vector<CU_DEV_SM_RESOURCE_GROUP_PARAMS> params(domains);
    for (int i = 0; i < domains; ++i) {
        params[i] = {};
        params[i].flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID;
        params[i].localityDomainId = static_cast<unsigned int>(i);
    }
    std::vector<CUdevResource> partitions(domains);
    if (result == CUDA_SUCCESS)
        result = cuDevSmResourceSplit(partitions.data(), domains, &smResource, &remainder, 0, params.data());
    for (int i = 0; result == CUDA_SUCCESS && i < domains; ++i) {
        CUdevResourceDesc desc{};
        result = cuDevResourceGenerateDesc(&desc, &partitions[i], 1);
        if (result == CUDA_SUCCESS) result = cuGreenCtxCreate(&greenContexts[i], desc, device, CU_GREEN_CTX_DEFAULT_STREAM);
        if (result == CUDA_SUCCESS) ++contextsCreated;
        if (result == CUDA_SUCCESS) result = cuGreenCtxStreamCreate(&streams[i], greenContexts[i], CU_STREAM_NON_BLOCKING, 0);
        if (result == CUDA_SUCCESS) ++streamsCreated;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
    prop.location.localized.deviceId = static_cast<unsigned char>(device);
    prop.location.localized.localityDomainId = 0;
    if (result == CUDA_SUCCESS)
        result = cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    allocationSize = granularity * static_cast<size_t>(domains);
    if (result == CUDA_SUCCESS) result = cuMemAddressReserve(&base, allocationSize, 0, 0, 0);
    for (int i = 0; result == CUDA_SUCCESS && i < domains; ++i) {
        ptrs[i] = base + static_cast<size_t>(i) * granularity;
        CUmemGenericAllocationHandle handle{};
        prop.location.localized.localityDomainId = static_cast<unsigned char>(i);
        result = cuMemCreate(&handle, granularity, &prop, 0);
        if (result == CUDA_SUCCESS) result = cuMemMap(ptrs[i], granularity, 0, handle, 0);
        if (result == CUDA_SUCCESS) {
            ++mappings;
            CUmemAccessDesc access{};
            access.location = prop.location;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            result = cuMemSetAccess(ptrs[i], granularity, &access, 1);
        }
        if (handle) {
            const CUresult releaseResult = cuMemRelease(handle);
            if (result == CUDA_SUCCESS) result = releaseResult;
        }
        if (result == CUDA_SUCCESS) {
            int locality = -1;
            result = cuPointerGetAttribute(&locality, CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, ptrs[i]);
            if (result == CUDA_SUCCESS && locality != i) result = CUDA_ERROR_UNKNOWN;
        }
        if (result == CUDA_SUCCESS) {
            CUdevResource streamResource{};
            result = cuStreamGetDevResource(streams[i], &streamResource, CU_DEV_RESOURCE_TYPE_SM);
            if (result == CUDA_SUCCESS &&
                (!(streamResource.sm.flags & CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID) ||
                 streamResource.sm.localityDomainId != static_cast<unsigned int>(i))) result = CUDA_ERROR_UNKNOWN;
        }
    }
    if (result != CUDA_SUCCESS) std::fprintf(stderr, "locality-domain operation failed (%d)\n", static_cast<int>(result));
    for (int i = 0; i < mappings; ++i) {
        const CUresult cleanup = cuMemUnmap(ptrs[i], granularity);
        if (result == CUDA_SUCCESS) result = cleanup;
    }
    if (base) {
        const CUresult cleanup = cuMemAddressFree(base, allocationSize);
        if (result == CUDA_SUCCESS) result = cleanup;
    }
    for (int i = 0; i < streamsCreated; ++i) {
        const CUresult cleanup = cuStreamDestroy(streams[i]);
        if (result == CUDA_SUCCESS) result = cleanup;
    }
    for (int i = 0; i < contextsCreated; ++i) {
        const CUresult cleanup = cuGreenCtxDestroy(greenContexts[i]);
        if (result == CUDA_SUCCESS) result = cleanup;
    }
    const CUresult cleanup = cuCtxDestroy(context);
    if (result == CUDA_SUCCESS) result = cleanup;
    if (result != CUDA_SUCCESS) {
        std::fprintf(stderr, "cleanup failed (%d)\n", static_cast<int>(result));
        return 1;
    }
    return 0;
}
#else
int runLocalityDomainsDriver()
{
    std::fprintf(stderr,
                 "SKIP 77: CUDA Driver locality-domain APIs are not present in the CUDA %d.%d headers "
                 "(this sample needs CUDA 13.4 or newer)\n",
                 CUDA_VERSION / 1000, (CUDA_VERSION % 1000) / 10);
    return 77;
}
#endif

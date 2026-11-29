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

/* Adapted from NVIDIA's localityDomains Runtime API sample. */
#include "localityDomains.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#if CUDART_VERSION >= 13040
static bool isUnsupported(cudaError_t error)
{
    return error == cudaErrorNotSupported || error == cudaErrorInvalidValue;
}

int runLocalityDomains()
{
    int device = 0, deviceCount = 0;
    cudaError_t error = cudaGetDeviceCount(&deviceCount);
    if (error == cudaErrorNoDevice || (error == cudaSuccess && deviceCount == 0)) {
        std::fprintf(stderr, "SKIP 77: no CUDA device is available\n");
        return 77;
    }
    if (error != cudaSuccess) {
        std::fprintf(stderr, "cudaGetDeviceCount failed: %s\n", cudaGetErrorString(error));
        return 1;
    }
    if ((error = cudaSetDevice(device)) != cudaSuccess) {
        std::fprintf(stderr, "cudaSetDevice failed: %s\n", cudaGetErrorString(error));
        return 1;
    }
    int poolSupported = 0, domainCount = 0, smsPerDomain = 0;
    error = cudaDeviceGetAttribute(&poolSupported, cudaDevAttrMemoryPoolsSupported, device);
    if (error != cudaSuccess && isUnsupported(error)) {
        std::fprintf(stderr, "SKIP 77: device memory-pool query is unsupported\n");
        cudaGetLastError();
        return 77;
    }
    if (error != cudaSuccess) {
        std::fprintf(stderr, "memory-pool capability query failed: %s\n", cudaGetErrorString(error));
        return 1;
    }
    if (poolSupported == 0) {
        std::fprintf(stderr, "SKIP 77: device memory pools are unsupported\n");
        return 77;
    }
    error = cudaDeviceGetAttribute(&domainCount, cudaDevAttrLocalityDomainCount, device);
    if (error != cudaSuccess) {
        if (isUnsupported(error)) {
            std::fprintf(stderr, "SKIP 77: locality-domain attributes are unsupported by this device/driver\n");
            cudaGetLastError();
            return 77;
        }
        std::fprintf(stderr, "locality-domain query failed: %s\n", cudaGetErrorString(error));
        return 1;
    }
    if (domainCount <= 0) {
        std::fprintf(stderr, "SKIP 77: device reports no locality domains\n");
        return 77;
    }
    if ((error = cudaDeviceGetAttribute(&smsPerDomain, cudaDevAttrLocalityDomainMultiprocessorCount, device)) != cudaSuccess) {
        if (isUnsupported(error)) {
            std::fprintf(stderr, "SKIP 77: locality-domain SM query is unsupported\n");
            cudaGetLastError();
            return 77;
        }
        std::fprintf(stderr, "locality-domain SM query failed: %s\n", cudaGetErrorString(error));
        return 1;
    }
    std::printf("CUDA Runtime API locality domains: %d domains, %d SMs/domain\n", domainCount, smsPerDomain);

    std::vector<cudaExecutionContext_t> contexts(domainCount, nullptr);
    std::vector<cudaStream_t> streams(domainCount, nullptr);
    std::vector<cudaMemPool_t> pools(domainCount, nullptr);
    std::vector<void *> pointers(domainCount, nullptr);
    std::vector<cudaDevResource> partitions(domainCount);
    cudaDevResource smResource{}, remainder{};
    error = cudaDeviceGetDevResource(device, &smResource, cudaDevResourceTypeSm);
    std::vector<cudaDevSmResourceGroupParams> params(domainCount);
    for (int i = 0; i < domainCount; ++i) {
        params[i] = {};
        params[i].flags = cudaDevSmResourceGroupLocalityDomainId;
        params[i].localityDomainId = static_cast<unsigned int>(i);
    }
    if (error == cudaSuccess)
        error = cudaDevSmResourceSplit(partitions.data(), domainCount, &smResource, &remainder, 0, params.data());
    int createdContexts = 0, createdStreams = 0, createdPools = 0, allocated = 0;
    for (int i = 0; error == cudaSuccess && i < domainCount; ++i) {
        cudaDevResourceDesc_t desc = nullptr;
        error = cudaDevResourceGenerateDesc(&desc, &partitions[i], 1);
        if (error == cudaSuccess) error = cudaGreenCtxCreate(&contexts[i], desc, device, 0);
        if (error == cudaSuccess) ++createdContexts;
        if (error == cudaSuccess) error = cudaExecutionCtxStreamCreate(&streams[i], contexts[i], cudaStreamNonBlocking, 0);
        if (error == cudaSuccess) ++createdStreams;
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.location.type = cudaMemLocationTypeDeviceLocalityDomain;
        props.location.localized.deviceId = static_cast<unsigned char>(device);
        props.location.localized.localityDomainId = static_cast<unsigned char>(i);
        if (error == cudaSuccess) error = cudaMemPoolCreate(&pools[i], &props);
        if (error == cudaSuccess) ++createdPools;
        if (error == cudaSuccess) error = cudaMallocFromPoolAsync(&pointers[i], 1 << 20, pools[i], streams[i]);
        if (error == cudaSuccess) ++allocated;
        if (error == cudaSuccess) error = cudaStreamSynchronize(streams[i]);
        if (error == cudaSuccess) {
            cudaDevResource actual{};
            error = cudaStreamGetDevResource(streams[i], &actual, cudaDevResourceTypeSm);
            if (error == cudaSuccess &&
                (!(actual.sm.flags & cudaDevSmResourceGroupLocalityDomainId) ||
                 actual.sm.localityDomainId != static_cast<unsigned int>(i))) error = cudaErrorUnknown;
        }
        if (error == cudaSuccess) {
            cudaPointerAttributes attributes{};
            error = cudaPointerGetAttributes(&attributes, pointers[i]);
            if (error == cudaSuccess && attributes.localityDomainOrdinal != i) error = cudaErrorUnknown;
        }
    }
    if (error != cudaSuccess) std::fprintf(stderr, "locality-domain operation failed: %s\n", cudaGetErrorString(error));
    for (int i = 0; i < allocated; ++i) {
        cudaError_t cleanup = cudaFreeAsync(pointers[i], streams[i]);
        if (error == cudaSuccess && cleanup != cudaSuccess) error = cleanup;
    }
    for (int i = 0; i < createdStreams; ++i) {
        cudaError_t cleanup = cudaStreamSynchronize(streams[i]);
        if (error == cudaSuccess && cleanup != cudaSuccess) error = cleanup;
        cleanup = cudaStreamDestroy(streams[i]);
        if (error == cudaSuccess && cleanup != cudaSuccess) error = cleanup;
    }
    for (int i = 0; i < createdContexts; ++i) {
        cudaError_t cleanup = cudaExecutionCtxDestroy(contexts[i]);
        if (error == cudaSuccess && cleanup != cudaSuccess) error = cleanup;
    }
    for (int i = 0; i < createdPools; ++i) {
        cudaError_t cleanup = cudaMemPoolDestroy(pools[i]);
        if (error == cudaSuccess && cleanup != cudaSuccess) error = cleanup;
    }
    return error == cudaSuccess ? 0 : 1;
}
#else
int runLocalityDomains()
{
    std::fprintf(stderr,
                 "SKIP 77: CUDA Runtime locality-domain APIs are not present in the CUDA %d.%d headers "
                 "(this sample needs CUDA 13.4 or newer)\n",
                 CUDART_VERSION / 1000, (CUDART_VERSION % 1000) / 10);
    return 77;
}
#endif

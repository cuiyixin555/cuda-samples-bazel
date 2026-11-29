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

/* Adapted from NVIDIA's warpAggregatedAtomicsCG sample. */
#include "warpAggregatedAtomicsCG.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <vector>

namespace cg = cooperative_groups;

__device__ static int warpAggregatedIncrement(int *counter)
{
    cg::coalesced_group active = cg::coalesced_threads();
    int base = 0;
    if (active.thread_rank() == 0) base = atomicAdd(counter, static_cast<int>(active.size()));
    return active.shfl(base, 0) + static_cast<int>(active.thread_rank());
}

__global__ static void filterPositive(const int *input, int count, int *output, int *outputCount)
{
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int index = first; index < count; index += stride) {
        if (input[index] > 0) output[warpAggregatedIncrement(outputCount)] = input[index];
    }
}

__global__ static void countBuckets(const int *input, int count, int bucketCount, int *counts)
{
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int index = first; index < count; index += stride) {
        const int bucket = input[index];
#if __CUDA_ARCH__ >= 700
        cg::coalesced_group active = cg::coalesced_threads();
        auto group = cg::labeled_partition(active, bucket);
        if (group.thread_rank() == 0) atomicAdd(&counts[bucket], static_cast<int>(group.size()));
#else
        atomicAdd(&counts[bucket], 1);
#endif
    }
}

__global__ static void maxBuckets(const int *input, const int *values, int count, int *maxima)
{
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int index = first; index < count; index += stride) {
        const int bucket = input[index];
#if __CUDA_ARCH__ >= 700
        cg::coalesced_group active = cg::coalesced_threads();
        auto group = cg::labeled_partition(active, bucket);
        const int groupMax = cg::reduce(group, values[index], cg::greater<int>());
        if (group.thread_rank() == 0) atomicMax(&maxima[bucket], groupMax);
#else
        atomicMax(&maxima[bucket], values[index]);
#endif
    }
}

cudaError_t runWarpAggregatedAtomics(const int *input, const int *values, int count,
                                    int bucketCount, int *filtered, int *filteredCount,
                                    int *counts, int *maxima)
{
    if (!input || !values || count <= 0 || bucketCount <= 0 || !filtered || !filteredCount || !counts || !maxima)
        return cudaErrorInvalidValue;
    for (int i = 0; i < count; ++i)
        if (input[i] < 0 || input[i] >= bucketCount) return cudaErrorInvalidValue;

    int *dInput = nullptr, *dValues = nullptr, *dFiltered = nullptr, *dFilteredCount = nullptr;
    int *dCounts = nullptr, *dMaxima = nullptr;
    cudaError_t error = cudaMalloc(&dInput, static_cast<size_t>(count) * sizeof(int));
    if (error == cudaSuccess) error = cudaMalloc(&dValues, static_cast<size_t>(count) * sizeof(int));
    if (error == cudaSuccess) error = cudaMalloc(&dFiltered, static_cast<size_t>(count) * sizeof(int));
    if (error == cudaSuccess) error = cudaMalloc(&dFilteredCount, sizeof(int));
    if (error == cudaSuccess) error = cudaMalloc(&dCounts, static_cast<size_t>(bucketCount) * sizeof(int));
    if (error == cudaSuccess) error = cudaMalloc(&dMaxima, static_cast<size_t>(bucketCount) * sizeof(int));
    if (error == cudaSuccess) error = cudaMemcpy(dInput, input, static_cast<size_t>(count) * sizeof(int), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = cudaMemcpy(dValues, values, static_cast<size_t>(count) * sizeof(int), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = cudaMemset(dFilteredCount, 0, sizeof(int));
    if (error == cudaSuccess) error = cudaMemset(dCounts, 0, static_cast<size_t>(bucketCount) * sizeof(int));
    if (error == cudaSuccess) error = cudaMemset(dMaxima, 0, static_cast<size_t>(bucketCount) * sizeof(int));
    if (error == cudaSuccess) {
        constexpr int threads = 256;
        const int blocks = (count + threads - 1) / threads;
        filterPositive<<<blocks, threads>>>(dInput, count, dFiltered, dFilteredCount);
        countBuckets<<<blocks, threads>>>(dInput, count, bucketCount, dCounts);
        maxBuckets<<<blocks, threads>>>(dInput, dValues, count, dMaxima);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess) error = cudaDeviceSynchronize();
    if (error == cudaSuccess) error = cudaMemcpy(filteredCount, dFilteredCount, sizeof(int), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) error = cudaMemcpy(filtered, dFiltered, static_cast<size_t>(*filteredCount) * sizeof(int), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) error = cudaMemcpy(counts, dCounts, static_cast<size_t>(bucketCount) * sizeof(int), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) error = cudaMemcpy(maxima, dMaxima, static_cast<size_t>(bucketCount) * sizeof(int), cudaMemcpyDeviceToHost);
    if (dMaxima) { const cudaError_t e = cudaFree(dMaxima); if (error == cudaSuccess) error = e; }
    if (dCounts) { const cudaError_t e = cudaFree(dCounts); if (error == cudaSuccess) error = e; }
    if (dFilteredCount) { const cudaError_t e = cudaFree(dFilteredCount); if (error == cudaSuccess) error = e; }
    if (dFiltered) { const cudaError_t e = cudaFree(dFiltered); if (error == cudaSuccess) error = e; }
    if (dValues) { const cudaError_t e = cudaFree(dValues); if (error == cudaSuccess) error = e; }
    if (dInput) { const cudaError_t e = cudaFree(dInput); if (error == cudaSuccess) error = e; }
    return error;
}

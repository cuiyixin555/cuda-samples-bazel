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

/* Adapted from NVIDIA's binaryPartitionCG sample. */
#include "binaryPartitionCG.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <vector>

namespace cg = cooperative_groups;

__global__ void oddEvenCountAndSum(const int *input, int count, int *oddCount, int *sums)
{
    cg::thread_block_tile<32> tile = cg::tiled_partition<32>(cg::this_thread_block());
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int index = first; index < count; index += stride) {
        const int value = input[index];
        auto subgroup = cg::binary_partition(tile, (value & 1) != 0);
        const int sum = cg::reduce(subgroup, value, cg::plus<int>());
        if (subgroup.thread_rank() == 0) {
            if (value & 1) {
                atomicAdd(oddCount, static_cast<int>(subgroup.size()));
                atomicAdd(&sums[0], sum);
            } else {
                atomicAdd(&sums[1], sum);
            }
        }
        cg::sync(tile);
    }
}

cudaError_t runBinaryPartition(const int *input, int count, int *oddCount, int sums[2])
{
    if (!input || count <= 0 || !oddCount || !sums) return cudaErrorInvalidValue;
    int *deviceInput = nullptr;
    int *deviceResults = nullptr;
    cudaError_t error = cudaMalloc(&deviceInput, static_cast<size_t>(count) * sizeof(int));
    if (error == cudaSuccess) error = cudaMalloc(&deviceResults, 3 * sizeof(int));
    if (error == cudaSuccess) error = cudaMemcpy(deviceInput, input, static_cast<size_t>(count) * sizeof(int), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) error = cudaMemset(deviceResults, 0, 3 * sizeof(int));
    if (error == cudaSuccess) {
        constexpr int threads = 256;
        const int blocks = (count + threads - 1) / threads;
        oddEvenCountAndSum<<<blocks, threads>>>(deviceInput, count, deviceResults, deviceResults + 1);
        error = cudaGetLastError();
    }
    int hostResults[3] = {};
    if (error == cudaSuccess) error = cudaMemcpy(hostResults, deviceResults, sizeof(hostResults), cudaMemcpyDeviceToHost);
    if (error == cudaSuccess) {
        *oddCount = hostResults[0];
        sums[0] = hostResults[1];
        sums[1] = hostResults[2];
    }
    if (deviceResults) {
        const cudaError_t freeError = cudaFree(deviceResults);
        if (error == cudaSuccess) error = freeError;
    }
    if (deviceInput) {
        const cudaError_t freeError = cudaFree(deviceInput);
        if (error == cudaSuccess) error = freeError;
    }
    return error;
}

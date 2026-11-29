/* Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

#include "cubDeviceFind.h"

#include <cuda_runtime.h>

#include <cstdio>

#if __has_include(<cub/version.cuh>)
#include <cub/version.cuh>
#if CUB_VERSION >= 300300
#define SAMPLE_HAS_CCCL_33 1
#endif
#endif

#if defined(SAMPLE_HAS_CCCL_33)
#include <cub/device/device_find.cuh>
#include <cuda/std/functional>
#include <thrust/device_vector.h>

#include <algorithm>
#include <vector>

namespace {
bool cuda_ok(cudaError_t status, const char* operation)
{
    if (status == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
    return false;
}

struct GreaterThan {
    int threshold;
    __host__ __device__ bool operator()(int value) const { return value > threshold; }
};

bool run_searches()
{
    const std::vector<int> input{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const std::vector<int> sorted{0, 2, 2, 4, 6, 8};
    const std::vector<int> queries{1, 2, 5, 8};
    thrust::device_vector<int> d_input(input.begin(), input.end());
    thrust::device_vector<int> d_sorted(sorted.begin(), sorted.end());
    thrust::device_vector<int> d_queries(queries.begin(), queries.end());
    thrust::device_vector<int> d_result(queries.size());
    thrust::device_vector<int> d_found(1);
    GreaterThan predicate{9};

    size_t temp_bytes = 0;
    if (!cuda_ok(cub::DeviceFind::FindIf(nullptr, temp_bytes, d_input.begin(), d_found.begin(),
                                         predicate, input.size()), "query DeviceFind::FindIf")) {
        return false;
    }
    thrust::device_vector<char> temp(temp_bytes);
    if (!cuda_ok(cub::DeviceFind::FindIf(thrust::raw_pointer_cast(temp.data()), temp_bytes,
                                         d_input.begin(), d_found.begin(), predicate, input.size()),
                 "DeviceFind::FindIf") ||
        !cuda_ok(cudaDeviceSynchronize(), "synchronize FindIf")) {
        return false;
    }
    const int found = d_found[0];
    const auto host_match = std::find_if(input.begin(), input.end(), predicate);
    const int expected_found = static_cast<int>(host_match - input.begin());
    if (found != expected_found) {
        std::fprintf(stderr, "FindIf mismatch: got %d, expected %d\n", found, expected_found);
        return false;
    }

    temp_bytes = 0;
    if (!cuda_ok(cub::DeviceFind::LowerBound(nullptr, temp_bytes, d_sorted.begin(),
                                             static_cast<int>(sorted.size()), d_queries.begin(),
                                             static_cast<int>(queries.size()), d_result.begin(),
                                             cuda::std::less{}), "query LowerBound")) {
        return false;
    }
    temp.resize(temp_bytes);
    if (!cuda_ok(cub::DeviceFind::LowerBound(thrust::raw_pointer_cast(temp.data()), temp_bytes,
                                             d_sorted.begin(), static_cast<int>(sorted.size()),
                                             d_queries.begin(), static_cast<int>(queries.size()),
                                             d_result.begin(), cuda::std::less{}), "LowerBound")) {
        return false;
    }
    thrust::device_vector<int> d_upper(queries.size());
    size_t upper_bytes = 0;
    if (!cuda_ok(cub::DeviceFind::UpperBound(nullptr, upper_bytes, d_sorted.begin(),
                                             static_cast<int>(sorted.size()), d_queries.begin(),
                                             static_cast<int>(queries.size()), d_upper.begin(),
                                             cuda::std::less{}), "query UpperBound")) {
        return false;
    }
    thrust::device_vector<char> upper_temp(upper_bytes);
    if (!cuda_ok(cub::DeviceFind::UpperBound(thrust::raw_pointer_cast(upper_temp.data()), upper_bytes,
                                             d_sorted.begin(), static_cast<int>(sorted.size()),
                                             d_queries.begin(), static_cast<int>(queries.size()),
                                             d_upper.begin(), cuda::std::less{}), "UpperBound") ||
        !cuda_ok(cudaDeviceSynchronize(), "synchronize bound searches")) {
        return false;
    }

    const std::vector<int> lower(d_result.begin(), d_result.end());
    const std::vector<int> upper(d_upper.begin(), d_upper.end());
    for (size_t i = 0; i < queries.size(); ++i) {
        const int expected_lower = static_cast<int>(
            std::lower_bound(sorted.begin(), sorted.end(), queries[i]) - sorted.begin());
        const int expected_upper = static_cast<int>(
            std::upper_bound(sorted.begin(), sorted.end(), queries[i]) - sorted.begin());
        if (lower[i] != expected_lower || upper[i] != expected_upper) {
            std::fprintf(stderr, "Bound mismatch for query %d: lower %d/%d, upper %d/%d\n",
                         queries[i], lower[i], expected_lower, upper[i], expected_upper);
            return false;
        }
    }
    std::printf("FindIf index: %d; lower/upper bounds for %zu queries validated\n",
                found, queries.size());
    return true;
}
}  // namespace
#endif

int run_cub_device_find()
{
#if !defined(SAMPLE_HAS_CCCL_33)
    std::puts("SKIP: CUB DeviceFind requires CCCL 3.3 or newer headers");
    return 77;
#else
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && count == 0)) {
        std::puts("SKIP: no usable CUDA device for CUB DeviceFind");
        return 77;
    }
    if (!cuda_ok(status, "cudaGetDeviceCount") || !cuda_ok(cudaSetDevice(0), "cudaSetDevice")) {
        return 1;
    }
    return run_searches() ? 0 : 1;
#endif
}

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

#include "cubDeviceSegmentedScan.h"

#include <cuda_runtime.h>

#include <cstdio>

#if __has_include(<cub/version.cuh>)
#include <cub/version.cuh>
#if CUB_VERSION >= 300300
#define SAMPLE_HAS_CCCL_33 1
#endif
#endif

#if defined(SAMPLE_HAS_CCCL_33)
#include <cub/device/device_segmented_scan.cuh>
#include <cuda/functional>
#include <thrust/device_vector.h>

#include <algorithm>
#include <limits>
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

std::vector<int> reference_exclusive_sum(const std::vector<int>& input,
                                         const std::vector<int>& offsets)
{
    std::vector<int> result(input.size(), 0);
    for (size_t segment = 0; segment + 1 < offsets.size(); ++segment) {
        int running = 0;
        for (int i = offsets[segment]; i < offsets[segment + 1]; ++i) {
            result[i] = running;
            running += input[i];
        }
    }
    return result;
}

std::vector<int> reference_inclusive_max(const std::vector<int>& input,
                                         const std::vector<int>& offsets)
{
    std::vector<int> result(input.size(), std::numeric_limits<int>::min());
    for (size_t segment = 0; segment + 1 < offsets.size(); ++segment) {
        int running = std::numeric_limits<int>::min();
        for (int i = offsets[segment]; i < offsets[segment + 1]; ++i) {
            running = std::max(running, input[i]);
            result[i] = running;
        }
    }
    return result;
}

bool run_scans()
{
    const std::vector<int> offsets{0, 3, 5, 8};
    const std::vector<int> sum_input{1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<int> max_input{3, 1, 4, 5, 2, 9, 7, 8};
    thrust::device_vector<int> d_offsets(offsets.begin(), offsets.end());
    thrust::device_vector<int> d_input(sum_input.begin(), sum_input.end());
    thrust::device_vector<int> d_output(sum_input.size());
    const int segment_count = static_cast<int>(offsets.size() - 1);
    const auto begin_offsets = d_offsets.begin();
    const auto end_offsets = d_offsets.begin() + 1;

    size_t temp_bytes = 0;
    if (!cuda_ok(cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
                     nullptr, temp_bytes, d_input.begin(), d_output.begin(),
                     begin_offsets, end_offsets, segment_count),
                 "query ExclusiveSegmentedSum")) {
        return false;
    }
    thrust::device_vector<char> temp(temp_bytes);
    if (!cuda_ok(cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
                     thrust::raw_pointer_cast(temp.data()), temp_bytes, d_input.begin(),
                     d_output.begin(), begin_offsets, end_offsets, segment_count),
                 "ExclusiveSegmentedSum") ||
        !cuda_ok(cudaDeviceSynchronize(), "synchronize exclusive scan")) {
        return false;
    }
    const std::vector<int> exclusive(d_output.begin(), d_output.end());
    const std::vector<int> expected_exclusive = reference_exclusive_sum(sum_input, offsets);
    if (exclusive != expected_exclusive) {
        std::fprintf(stderr, "Exclusive segmented sum did not match CPU reference\n");
        return false;
    }

    d_input.assign(max_input.begin(), max_input.end());
    auto maximum = [] __host__ __device__(int left, int right) {
        return cuda::maximum<int>{}(left, right);
    };
    temp_bytes = 0;
    if (!cuda_ok(cub::DeviceSegmentedScan::InclusiveSegmentedScan(
                     nullptr, temp_bytes, d_input.begin(), d_output.begin(),
                     begin_offsets, end_offsets, segment_count, maximum),
                 "query InclusiveSegmentedScan")) {
        return false;
    }
    temp.resize(temp_bytes);
    if (!cuda_ok(cub::DeviceSegmentedScan::InclusiveSegmentedScan(
                     thrust::raw_pointer_cast(temp.data()), temp_bytes, d_input.begin(),
                     d_output.begin(), begin_offsets, end_offsets, segment_count, maximum),
                 "InclusiveSegmentedScan") ||
        !cuda_ok(cudaDeviceSynchronize(), "synchronize inclusive scan")) {
        return false;
    }
    const std::vector<int> inclusive(d_output.begin(), d_output.end());
    const std::vector<int> expected_inclusive = reference_inclusive_max(max_input, offsets);
    if (inclusive != expected_inclusive) {
        std::fprintf(stderr, "Inclusive segmented maximum did not match CPU reference\n");
        return false;
    }
    std::puts("Exclusive sum and inclusive running maximum validated across three segments");
    return true;
}
}  // namespace
#endif

int run_cub_device_segmented_scan()
{
#if !defined(SAMPLE_HAS_CCCL_33)
    std::puts("SKIP: CUB DeviceSegmentedScan requires CCCL 3.3 or newer headers");
    return 77;
#else
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && count == 0)) {
        std::puts("SKIP: no usable CUDA device for CUB DeviceSegmentedScan");
        return 77;
    }
    if (!cuda_ok(status, "cudaGetDeviceCount") || !cuda_ok(cudaSetDevice(0), "cudaSetDevice")) {
        return 1;
    }
    return run_scans() ? 0 : 1;
#endif
}

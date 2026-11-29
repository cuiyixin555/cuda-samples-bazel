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

#include "cubDeviceTransform.h"

#include <cuda_runtime.h>

#include <cstdio>

#if __has_include(<cub/version.cuh>)
#include <cub/version.cuh>
#if CUB_VERSION >= 300300
#define SAMPLE_HAS_CCCL_33 1
#endif
#endif

#if defined(SAMPLE_HAS_CCCL_33)
#include <cub/device/device_transform.cuh>
#include <cuda/iterator>
#include <cuda/std/tuple>
#include <thrust/device_vector.h>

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

bool run_transforms()
{
    const std::vector<int> a{0, -2, 5, 3};
    const std::vector<float> b{5.2f, 3.1f, -1.1f, 3.0f};
    thrust::device_vector<int> d_a(a.begin(), a.end());
    thrust::device_vector<float> d_b(b.begin(), b.end());
    thrust::device_vector<int> d_result(a.size());
    const auto counting = cuda::counting_iterator<int>{100};
    auto scale_and_add = [] __host__ __device__(int x, float y, int z) {
        return static_cast<int>((x + y) * z);
    };

    if (!cuda_ok(cub::DeviceTransform::Transform(
                     cuda::std::tuple{d_a.begin(), d_b.begin(), counting},
                     d_result.begin(), a.size(), scale_and_add),
                 "DeviceTransform N-to-1")) {
        return false;
    }
    if (!cuda_ok(cudaDeviceSynchronize(), "synchronize N-to-1 transform")) {
        return false;
    }
    const std::vector<int> scaled(d_result.begin(), d_result.end());
    for (size_t i = 0; i < a.size(); ++i) {
        const int expected = static_cast<int>((a[i] + b[i]) * static_cast<int>(100 + i));
        if (scaled[i] != expected) {
            std::fprintf(stderr, "N-to-1 transform mismatch at %zu: got %d, expected %d\n",
                         i, scaled[i], expected);
            return false;
        }
    }

    const std::vector<int> left{1, 5, 10, 7, 3};
    const std::vector<int> right{4, 2, 8, 1, 9};
    thrust::device_vector<int> d_left(left.begin(), left.end());
    thrust::device_vector<int> d_right(right.begin(), right.end());
    thrust::device_vector<int> d_sum(left.size());
    thrust::device_vector<int> d_difference(left.size());
    auto fused = [] __host__ __device__(int x, int y) -> cuda::std::tuple<int, int> {
        return {x + y, x - y};
    };

    if (!cuda_ok(cub::DeviceTransform::Transform(
                     cuda::std::tuple{d_left.begin(), d_right.begin()},
                     cuda::std::tuple{d_sum.begin(), d_difference.begin()},
                     left.size(), fused),
                 "DeviceTransform N-to-M") ||
        !cuda_ok(cudaDeviceSynchronize(), "synchronize N-to-M transform")) {
        return false;
    }
    const std::vector<int> sums(d_sum.begin(), d_sum.end());
    const std::vector<int> differences(d_difference.begin(), d_difference.end());
    for (size_t i = 0; i < left.size(); ++i) {
        if (sums[i] != left[i] + right[i] || differences[i] != left[i] - right[i]) {
            std::fprintf(stderr, "N-to-M transform mismatch at %zu\n", i);
            return false;
        }
    }
    std::puts("N=3 to 1 transform and fused N=2 to M=2 transform validated");
    return true;
}
}  // namespace
#endif

int run_cub_device_transform()
{
#if !defined(SAMPLE_HAS_CCCL_33)
    std::puts("SKIP: CUB DeviceTransform requires CCCL 3.3 or newer headers");
    return 77;
#else
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && count == 0)) {
        std::puts("SKIP: no usable CUDA device for CUB DeviceTransform");
        return 77;
    }
    if (!cuda_ok(status, "cudaGetDeviceCount") || !cuda_ok(cudaSetDevice(0), "cudaSetDevice")) {
        return 1;
    }
    return run_transforms() ? 0 : 1;
#endif
}

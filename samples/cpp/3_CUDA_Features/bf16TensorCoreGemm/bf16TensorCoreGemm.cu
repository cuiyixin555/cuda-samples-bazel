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

#include "bf16TensorCoreGemm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
constexpr int kM = 32;
constexpr int kN = 32;
constexpr int kK = 32;
constexpr int kTile = 16;

bool cuda_ok(cudaError_t status, const char* operation)
{
    if (status == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
    return false;
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : pointer_(nullptr), status_(cudaMalloc(&pointer_, count * sizeof(T))) {}
    ~DeviceBuffer()
    {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    cudaError_t status() const { return status_; }
    T* get() const { return pointer_; }

private:
    T* pointer_;
    cudaError_t status_;
};

__global__ void bfloat16_gemm(const __nv_bfloat16* a,
                              const __nv_bfloat16* b,
                              float* result,
                              int tiles_n)
{
#if __CUDA_ARCH__ >= 800
    const int warp = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
    const int tile_count = (kM / kTile) * tiles_n;
    if (warp >= tile_count) {
        return;
    }
    const int tile_m = warp / tiles_n;
    const int tile_n = warp % tiles_n;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, kTile, kTile, kTile, float> accum;
    nvcuda::wmma::fill_fragment(accum, 0.0f);
    for (int k = 0; k < kK; k += kTile) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, kTile, kTile, kTile,
                               __nv_bfloat16, nvcuda::wmma::row_major> a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, kTile, kTile, kTile,
                               __nv_bfloat16, nvcuda::wmma::col_major> b_frag;
        nvcuda::wmma::load_matrix_sync(a_frag, a + tile_m * kTile * kK + k, kK);
        nvcuda::wmma::load_matrix_sync(b_frag, b + tile_n * kTile * kK + k, kK);
        nvcuda::wmma::mma_sync(accum, a_frag, b_frag, accum);
    }
    nvcuda::wmma::store_matrix_sync(result + tile_m * kTile * kN + tile_n * kTile,
                                    accum, kN, nvcuda::wmma::mem_row_major);
#endif
}
}  // namespace

int run_bf16_tensor_core_gemm()
{
    int count = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&count);
    if (count_status == cudaErrorNoDevice || count_status == cudaErrorInsufficientDriver ||
        (count_status == cudaSuccess && count == 0)) {
        std::puts("SKIP: no usable CUDA device");
        return 77;
    }
    if (!cuda_ok(count_status, "cudaGetDeviceCount") || !cuda_ok(cudaSetDevice(0), "cudaSetDevice")) {
        return 1;
    }

    cudaDeviceProp properties{};
    if (!cuda_ok(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties")) {
        return 1;
    }
    if (properties.major < 8) {
        std::printf("SKIP: bfloat16 WMMA requires SM 8.0+, found SM %d.%d\n",
                    properties.major, properties.minor);
        return 77;
    }

    std::vector<__nv_bfloat16> a(kM * kK);
    std::vector<__nv_bfloat16> b(kK * kN);
    std::vector<float> output(kM * kN);
    for (int row = 0; row < kM; ++row) {
        for (int k = 0; k < kK; ++k) {
            a[row * kK + k] = __float2bfloat16_rn(static_cast<float>((row + 2 * k) % 9 - 4) * 0.125f);
        }
    }
    for (int col = 0; col < kN; ++col) {
        for (int k = 0; k < kK; ++k) {
            b[col * kK + k] = __float2bfloat16_rn(static_cast<float>((3 * col + k) % 7 - 3) * 0.125f);
        }
    }

    DeviceBuffer<__nv_bfloat16> device_a(a.size());
    DeviceBuffer<__nv_bfloat16> device_b(b.size());
    DeviceBuffer<float> device_output(output.size());
    if (!cuda_ok(device_a.status(), "cudaMalloc(A)") || !cuda_ok(device_b.status(), "cudaMalloc(B)") ||
        !cuda_ok(device_output.status(), "cudaMalloc(output)")) {
        return 1;
    }
    if (!cuda_ok(cudaMemcpy(device_a.get(), a.data(), a.size() * sizeof(a[0]), cudaMemcpyHostToDevice), "copy A") ||
        !cuda_ok(cudaMemcpy(device_b.get(), b.data(), b.size() * sizeof(b[0]), cudaMemcpyHostToDevice), "copy B")) {
        return 1;
    }

    constexpr int warps_per_block = 4;
    bfloat16_gemm<<<1, warps_per_block * 32>>>(device_a.get(), device_b.get(), device_output.get(), kN / kTile);
    if (!cuda_ok(cudaGetLastError(), "launch bfloat16_gemm") ||
        !cuda_ok(cudaDeviceSynchronize(), "synchronize bfloat16_gemm") ||
        !cuda_ok(cudaMemcpy(output.data(), device_output.get(), output.size() * sizeof(output[0]),
                            cudaMemcpyDeviceToHost), "copy output")) {
        return 1;
    }

    for (int row = 0; row < kM; ++row) {
        for (int col = 0; col < kN; ++col) {
            float expected = 0.0f;
            for (int k = 0; k < kK; ++k) {
                expected += __bfloat162float(a[row * kK + k]) * __bfloat162float(b[col * kK + k]);
            }
            const float actual = output[row * kN + col];
            const float tolerance = 2.0e-4f * std::max(1.0f, std::fabs(expected));
            if (!std::isfinite(actual) || std::fabs(actual - expected) > tolerance) {
                std::fprintf(stderr, "Mismatch at (%d,%d): GPU %.8g, CPU %.8g\n", row, col, actual, expected);
                return 1;
            }
        }
    }
    return 0;
}

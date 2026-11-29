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

#include "conjugateGradientMultiBlockCG.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace cg = cooperative_groups;

namespace {
constexpr int kSize = 256;
constexpr int kBlockSize = 128;
constexpr int kMaxIterations = 256;

bool check(cudaError_t status, const char* operation)
{
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return false;
}

__device__ double grid_dot(const float* a, const float* b, double* partials,
                           double* result, cg::grid_group grid)
{
    const unsigned int rank = grid.thread_rank();
    const unsigned int count = grid.size();
    double sum = 0.0;
    for (int i = static_cast<int>(rank); i < kSize; i += static_cast<int>(count))
        sum += static_cast<double>(a[i]) * b[i];
    partials[rank] = sum;
    grid.sync();
    if (rank == 0) {
        double total = 0.0;
        for (unsigned int i = 0; i < count; ++i) total += partials[i];
        *result = total;
    }
    grid.sync();
    return *result;
}

__global__ void cooperative_cg(float* x, float* r, float* p, float* ap,
                               double* partials, double* scalar)
{
    cg::grid_group grid = cg::this_grid();
    const unsigned int rank = grid.thread_rank();
    const unsigned int count = grid.size();
    for (int i = static_cast<int>(rank); i < kSize; i += static_cast<int>(count)) {
        x[i] = 0.0f;
        r[i] = 1.0f;
        p[i] = 1.0f;
    }
    grid.sync();
    double rr = grid_dot(r, r, partials, scalar, grid);

    for (int iteration = 0; iteration < kMaxIterations && rr > 1.0e-12; ++iteration) {
        for (int i = static_cast<int>(rank); i < kSize; i += static_cast<int>(count))
            ap[i] = 4.0f * p[i] - (i > 0 ? p[i - 1] : 0.0f) -
                    (i + 1 < kSize ? p[i + 1] : 0.0f);
        grid.sync();
        const double pap = grid_dot(p, ap, partials, scalar, grid);
        const float alpha = static_cast<float>(rr / pap);
        for (int i = static_cast<int>(rank); i < kSize; i += static_cast<int>(count)) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        grid.sync();
        const double next_rr = grid_dot(r, r, partials, scalar, grid);
        if (next_rr <= 1.0e-12) {
            rr = next_rr;
            break;
        }
        const float beta = static_cast<float>(next_rr / rr);
        for (int i = static_cast<int>(rank); i < kSize; i += static_cast<int>(count))
            p[i] = r[i] + beta * p[i];
        grid.sync();
        rr = next_rr;
    }
}

std::vector<double> cpu_reference()
{
    std::vector<double> x(kSize, 0.0), r(kSize, 1.0), p(kSize, 1.0), ap(kSize);
    double rr = kSize;
    for (int iteration = 0; iteration < kMaxIterations && rr > 1.0e-12; ++iteration) {
        for (int i = 0; i < kSize; ++i)
            ap[i] = 4.0 * p[i] - (i > 0 ? p[i - 1] : 0.0) -
                    (i + 1 < kSize ? p[i + 1] : 0.0);
        double pap = 0.0;
        for (int i = 0; i < kSize; ++i) pap += p[i] * ap[i];
        const double alpha = rr / pap;
        double next_rr = 0.0;
        for (int i = 0; i < kSize; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            next_rr += r[i] * r[i];
        }
        if (next_rr <= 1.0e-12) break;
        const double beta = next_rr / rr;
        for (int i = 0; i < kSize; ++i) p[i] = r[i] + beta * p[i];
        rr = next_rr;
    }
    return x;
}
}  // namespace

int run_conjugate_gradient_multiblock()
{
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status == cudaErrorNoDevice || device_status == cudaErrorInsufficientDriver ||
        (device_status == cudaSuccess && device_count == 0)) {
        std::puts("SKIP: no CUDA device is available for multi-block cooperative CG");
        return 77;
    }
    if (!check(device_status, "cudaGetDeviceCount")) return 1;

    int device = 0;
    if (!check(cudaGetDevice(&device), "cudaGetDevice")) return 1;
    cudaDeviceProp properties{};
    if (!check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties")) return 1;
    if (!properties.cooperativeLaunch) return 77;

    int blocks_per_sm = 0;
    if (!check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                   &blocks_per_sm, cooperative_cg, kBlockSize, 0), "cooperative occupancy")) return 1;
    const int blocks = std::min(properties.multiProcessorCount, blocks_per_sm);
    if (blocks < 1) return 77;

    float *x = nullptr, *r = nullptr, *p = nullptr, *ap = nullptr;
    double *partials = nullptr, *scalar = nullptr;
    const std::size_t vector_bytes = kSize * sizeof(float);
    const std::size_t partial_bytes = blocks * kBlockSize * sizeof(double);
    bool ok = check(cudaMallocManaged(&x, vector_bytes), "cudaMallocManaged(x)") &&
              check(cudaMallocManaged(&r, vector_bytes), "cudaMallocManaged(r)") &&
              check(cudaMallocManaged(&p, vector_bytes), "cudaMallocManaged(p)") &&
              check(cudaMallocManaged(&ap, vector_bytes), "cudaMallocManaged(ap)") &&
              check(cudaMallocManaged(&partials, partial_bytes), "cudaMallocManaged(partials)") &&
              check(cudaMallocManaged(&scalar, sizeof(double)), "cudaMallocManaged(scalar)");
    if (ok) {
        void* args[] = {&x, &r, &p, &ap, &partials, &scalar};
        ok = check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(cooperative_cg),
                                               dim3(blocks), dim3(kBlockSize), args),
                   "cudaLaunchCooperativeKernel") &&
             check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    }
    std::vector<float> result(kSize);
    if (ok) std::copy(x, x + kSize, result.begin());
    if (scalar) cudaFree(scalar);
    if (partials) cudaFree(partials);
    if (ap) cudaFree(ap);
    if (p) cudaFree(p);
    if (r) cudaFree(r);
    if (x) cudaFree(x);
    if (!ok) return 1;

    const auto reference = cpu_reference();
    double max_error = 0.0;
    for (int i = 0; i < kSize; ++i)
        max_error = std::max(max_error, std::fabs(static_cast<double>(result[i]) - reference[i]));
    std::printf("Multi-block CG: max |x_gpu - x_cpu| = %.3e\n", max_error);
    return max_error < 2.0e-5 ? 0 : 1;
}

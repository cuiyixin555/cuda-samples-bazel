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

#include "conjugateGradientMultiDeviceCG.h"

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

struct MultiDeviceData {
    volatile unsigned char* arrived;
    unsigned int device_count;
    unsigned int device_rank;
};

bool check(cudaError_t status, const char* operation)
{
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return false;
}

class PeerGroup
{
public:
    __device__ PeerGroup(MultiDeviceData data, cg::grid_group grid) : data_(data), grid_(grid) {}

    __device__ unsigned int size() const { return data_.device_count * grid_.size(); }

    __device__ unsigned int thread_rank() const
    {
        return data_.device_rank * grid_.size() + grid_.thread_rank();
    }

    __device__ void sync() const
    {
        grid_.sync();
        if (grid_.thread_rank() == 0) {
            if (data_.device_rank == 0) {
                for (unsigned int i = 0; i + 1 < data_.device_count; ++i) {
                    while (load(data_.arrived + i) == 0) {}
                }
                for (unsigned int i = 0; i + 1 < data_.device_count; ++i) store(data_.arrived + i, 0);
                __threadfence_system();
            } else {
                store(data_.arrived + data_.device_rank - 1, 1);
                while (load(data_.arrived + data_.device_rank - 1) != 0) {}
            }
        }
        grid_.sync();
    }

private:
    __device__ static unsigned char load(volatile unsigned char* address)
    {
#if __CUDA_ARCH__ >= 700
        unsigned int value;
        asm volatile("ld.acquire.sys.global.u8 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
        return static_cast<unsigned char>(value);
#else
        return *address;
#endif
    }

    __device__ static void store(volatile unsigned char* address, unsigned char value)
    {
#if __CUDA_ARCH__ >= 700
        const unsigned int register_value = value;
        asm volatile("st.release.sys.global.u8 [%1], %0;" : : "r"(register_value), "l"(address) : "memory");
#else
        *address = value;
#endif
    }

    MultiDeviceData data_;
    cg::grid_group grid_;
};

__device__ double grid_dot(const float* a, const float* b, double* partials,
                           double* result, const PeerGroup& group, cg::grid_group grid)
{
    const unsigned int rank = group.thread_rank();
    const unsigned int count = group.size();
    double sum = 0.0;
    for (int i = static_cast<int>(rank); i < kSize; i += static_cast<int>(count))
        sum += static_cast<double>(a[i]) * b[i];
    partials[rank] = sum;
    group.sync();
    if (rank == 0) {
        double total = 0.0;
        for (unsigned int i = 0; i < count; ++i) total += partials[i];
        *result = total;
    }
    group.sync();
    return *result;
}

__global__ void multi_device_cg(float* x, float* r, float* p, float* ap,
                                double* partials, double* scalar, MultiDeviceData data)
{
    cg::grid_group grid = cg::this_grid();
    PeerGroup group(data, grid);
    const unsigned int rank = group.thread_rank();
    const unsigned int count = group.size();
    for (int i = static_cast<int>(rank); i < kSize; i += static_cast<int>(count)) {
        x[i] = 0.0f;
        r[i] = 1.0f;
        p[i] = 1.0f;
    }
    group.sync();
    double rr = grid_dot(r, r, partials, scalar, group, grid);

    for (int iteration = 0; iteration < kMaxIterations && rr > 1.0e-12; ++iteration) {
        for (int i = static_cast<int>(rank); i < kSize; i += static_cast<int>(count))
            ap[i] = 4.0f * p[i] - (i > 0 ? p[i - 1] : 0.0f) -
                    (i + 1 < kSize ? p[i + 1] : 0.0f);
        group.sync();
        const double pap = grid_dot(p, ap, partials, scalar, group, grid);
        const float alpha = static_cast<float>(rr / pap);
        for (int i = static_cast<int>(rank); i < kSize; i += static_cast<int>(count)) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        group.sync();
        const double next_rr = grid_dot(r, r, partials, scalar, group, grid);
        if (next_rr <= 1.0e-12) {
            rr = next_rr;
            break;
        }
        const float beta = static_cast<float>(next_rr / rr);
        for (int i = static_cast<int>(rank); i < kSize; i += static_cast<int>(count))
            p[i] = r[i] + beta * p[i];
        group.sync();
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

int run_conjugate_gradient_multidevice()
{
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status == cudaErrorNoDevice || device_status == cudaErrorInsufficientDriver ||
        (device_status == cudaSuccess && device_count == 0)) {
        std::puts("SKIP: no CUDA devices are available for multi-device cooperative CG");
        return 77;
    }
    if (!check(device_status, "cudaGetDeviceCount")) return 1;
    if (device_count < 2) return 77;

    int devices[2] = {-1, -1};
    int selected = 0;
    cudaDeviceProp first_properties{};
    for (int candidate = 0; candidate < device_count && selected < 2; ++candidate) {
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, candidate) != cudaSuccess ||
            !properties.managedMemory || !properties.cooperativeLaunch) continue;
        if (selected == 0) {
            first_properties = properties;
            devices[selected++] = candidate;
        } else if (properties.major == first_properties.major && properties.minor == first_properties.minor) {
            int forward = 0, reverse = 0;
            if (cudaDeviceCanAccessPeer(&forward, devices[0], candidate) == cudaSuccess && forward &&
                cudaDeviceCanAccessPeer(&reverse, candidate, devices[0]) == cudaSuccess && reverse) {
                devices[selected++] = candidate;
            }
        }
    }
    if (selected < 2) {
        std::puts("SKIP: no compatible peer-accessible cooperative GPU pair is available");
        return 77;
    }

    for (int i = 0; i < 2; ++i) {
        if (!check(cudaSetDevice(devices[i]), "cudaSetDevice")) return 1;
        const int peer = devices[1 - i];
        const cudaError_t peer_status = cudaDeviceEnablePeerAccess(peer, 0);
        if (peer_status != cudaSuccess && peer_status != cudaErrorPeerAccessAlreadyEnabled) {
            std::puts("SKIP: peer access could not be enabled between the selected GPUs");
            cudaGetLastError();
            return 77;
        }
    }

    float *x = nullptr, *r = nullptr, *p = nullptr, *ap = nullptr;
    double *partials = nullptr, *scalar = nullptr;
    unsigned char* host_flags = nullptr;
    unsigned char* device_flags = nullptr;
    const std::size_t vector_bytes = kSize * sizeof(float);
    const std::size_t partial_bytes = 2 * kBlockSize * sizeof(double);
    bool ok = check(cudaSetDevice(devices[0]), "select allocation device") &&
              check(cudaMallocManaged(&x, vector_bytes), "cudaMallocManaged(x)") &&
              check(cudaMallocManaged(&r, vector_bytes), "cudaMallocManaged(r)") &&
              check(cudaMallocManaged(&p, vector_bytes), "cudaMallocManaged(p)") &&
              check(cudaMallocManaged(&ap, vector_bytes), "cudaMallocManaged(ap)") &&
              check(cudaMallocManaged(&partials, partial_bytes), "cudaMallocManaged(partials)") &&
              check(cudaMallocManaged(&scalar, sizeof(double)), "cudaMallocManaged(scalar)") &&
              check(cudaHostAlloc(&host_flags, sizeof(unsigned char), cudaHostAllocMapped),
                    "cudaHostAlloc(peer barrier)") &&
              check(cudaHostGetDevicePointer(&device_flags, host_flags, 0), "cudaHostGetDevicePointer");
    if (ok) {
        *host_flags = 0;
        void* allocations[] = {x, r, p, ap, partials, scalar};
        const std::size_t sizes[] = {vector_bytes, vector_bytes, vector_bytes, vector_bytes,
                                     partial_bytes, sizeof(double)};
        for (int device : devices) {
            const cudaMemLocation location{cudaMemLocationTypeDevice, device};
            for (std::size_t i = 0; i < sizeof(allocations) / sizeof(allocations[0]); ++i) {
                if (!check(cudaMemAdvise(allocations[i], sizes[i], cudaMemAdviseSetAccessedBy, location),
                           "cudaMemAdvise(SetAccessedBy)")) {
                    ok = false;
                    break;
                }
            }
        }
    }
    cudaStream_t streams[2]{};
    if (ok) {
        for (int i = 0; i < 2; ++i) {
            ok = check(cudaSetDevice(devices[i]), "select launch device") &&
                 check(cudaStreamCreate(&streams[i]), "cudaStreamCreate");
            if (!ok) break;
        }
    }
    if (ok) {
        for (int i = 0; i < 2; ++i) {
            MultiDeviceData data{device_flags, 2, static_cast<unsigned int>(i)};
            void* args[] = {&x, &r, &p, &ap, &partials, &scalar, &data};
            if (!check(cudaSetDevice(devices[i]), "select cooperative device") ||
                !check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(multi_device_cg),
                                                   dim3(1), dim3(kBlockSize), args, 0, streams[i]),
                       "cudaLaunchCooperativeKernel")) {
                ok = false;
                break;
            }
        }
    }
    if (ok) {
        for (int i = 0; i < 2; ++i) {
            check(cudaSetDevice(devices[i]), "select synchronization device");
            ok = check(cudaStreamSynchronize(streams[i]), "cudaStreamSynchronize") && ok;
        }
    }

    std::vector<float> result(kSize);
    if (ok) std::copy(x, x + kSize, result.begin());
    for (int i = 0; i < 2; ++i) {
        if (streams[i]) {
            cudaSetDevice(devices[i]);
            cudaStreamDestroy(streams[i]);
        }
    }
    if (scalar) cudaFree(scalar);
    if (partials) cudaFree(partials);
    if (ap) cudaFree(ap);
    if (p) cudaFree(p);
    if (r) cudaFree(r);
    if (x) cudaFree(x);
    if (host_flags) cudaFreeHost(host_flags);
    if (!ok) return 77;

    const auto reference = cpu_reference();
    double max_error = 0.0;
    for (int i = 0; i < kSize; ++i)
        max_error = std::max(max_error, std::fabs(static_cast<double>(result[i]) - reference[i]));
    std::printf("Multi-device CG (2 GPUs): max |x_gpu - x_cpu| = %.3e\n", max_error);
    return max_error < 2.0e-5 ? 0 : 1;
}

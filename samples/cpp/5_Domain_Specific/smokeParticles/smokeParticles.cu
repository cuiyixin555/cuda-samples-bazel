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

#include "smokeParticles.h"

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int N = 1027;
constexpr float dt = 0.1f, damping = 0.97f, amplitude = 0.02f;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> struct Buffer {
    T *p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};

__global__ void integrate(float4 *position, float4 *velocity, float *depth, int *index) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float4 p = position[i], v = velocity[i];
    p.w = p.w < v.w ? p.w + dt : v.w;
    v.y += 0.3f * dt;
    v.x += amplitude * sinf(p.x * 2.0f + 0.4f);
    v.y += amplitude * sinf(p.y * 2.0f + 0.4f);
    v.z += amplitude * sinf(p.z * 2.0f + 0.4f);
    p.x += v.x * dt; p.y += v.y * dt; p.z += v.z * dt;
    v.x *= damping; v.y *= damping; v.z *= damping;
    position[i] = p; velocity[i] = v;
    depth[i] = -p.z; index[i] = i;
}

bool near(float a, float b) { return std::fabs(a-b) < 2e-6f; }
}

int runSample() {
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && count == 0)) {
        std::puts("SKIP: no usable CUDA device"); return 77;
    }
    try {
        check(status);
        std::vector<float4> pos(N), vel(N);
        for (int i = 0; i < N; ++i) {
            pos[i] = make_float4((i%31)*0.01f, (i%19)*0.02f, i*0.001f, i%2 ? 0.95f : 1.0f);
            vel[i] = make_float4(0.1f, -0.02f, 0.03f, 1.0f);
        }
        Buffer<float4> dp(N), dv(N);
        Buffer<float> dd(N);
        Buffer<int> di(N);
        check(cudaMemcpy(dp.p, pos.data(), N*sizeof(float4), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dv.p, vel.data(), N*sizeof(float4), cudaMemcpyHostToDevice));
        integrate<<<(N+127)/128, 128>>>(dp.p, dv.p, dd.p, di.p);
        check(cudaGetLastError());
        thrust::sort_by_key(thrust::device_pointer_cast(dd.p),
                            thrust::device_pointer_cast(dd.p+N),
                            thrust::device_pointer_cast(di.p));
        std::vector<float4> outp(N), outv(N);
        std::vector<float> depth(N);
        std::vector<int> index(N);
        check(cudaMemcpy(outp.data(), dp.p, N*sizeof(float4), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(outv.data(), dv.p, N*sizeof(float4), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(depth.data(), dd.p, N*sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(index.data(), di.p, N*sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) {
            float4 p = pos[i], v = vel[i];
            p.w = p.w < v.w ? p.w+dt : v.w;
            v.y += 0.3f*dt;
            v.x += amplitude*std::sin(p.x*2+0.4f);
            v.y += amplitude*std::sin(p.y*2+0.4f);
            v.z += amplitude*std::sin(p.z*2+0.4f);
            p.x += v.x*dt; p.y += v.y*dt; p.z += v.z*dt;
            v.x *= damping; v.y *= damping; v.z *= damping;
            if (!near(p.x,outp[i].x) || !near(p.y,outp[i].y) || !near(p.z,outp[i].z) ||
                !near(p.w,outp[i].w) || !near(v.x,outv[i].x) || !near(v.y,outv[i].y) ||
                !near(v.z,outv[i].z) || !near(v.w,outv[i].w))
                throw std::runtime_error("particle mismatch at " + std::to_string(i));
            if (index[i] < 0 || index[i] >= N || !near(depth[i],-outp[index[i]].z) ||
                (i && depth[i] < depth[i-1]))
                throw std::runtime_error("depth sort mismatch at " + std::to_string(i));
        }
        std::puts("PASS: headless smoke integration and depth sorting");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1;
    }
}

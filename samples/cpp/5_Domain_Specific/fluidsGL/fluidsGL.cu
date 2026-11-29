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

#include "fluidsGL.h"

#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int W = 32, H = 24, N = W * H, F = (W / 2 + 1) * H;
constexpr float dt = 0.25f, viscosity = 0.2f, pi = 3.14159265358979323846f;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void checkfft(cufftResult e) {
    if (e != CUFFT_SUCCESS) throw std::runtime_error("cuFFT error " + std::to_string(e));
}
template<class T> struct Buffer {
    T *p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};
struct Plans {
    cufftHandle forward = 0, inverse = 0;
    ~Plans() { if (forward) cufftDestroy(forward); if (inverse) cufftDestroy(inverse); }
};

__device__ int wrap(int x, int n) { return (x % n + n) % n; }

__global__ void advect(const float2 *velocity, float *vx, float *vy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int x = i % W, y = i / W;
    float2 v = velocity[i];
    float px = x - dt * v.x * W, py = y - dt * v.y * H;
    int x0 = (int)floorf(px), y0 = (int)floorf(py);
    float fx = px - x0, fy = py - y0;
    float2 a = velocity[wrap(y0, H) * W + wrap(x0, W)];
    float2 b = velocity[wrap(y0, H) * W + wrap(x0 + 1, W)];
    float2 c = velocity[wrap(y0 + 1, H) * W + wrap(x0, W)];
    float2 d = velocity[wrap(y0 + 1, H) * W + wrap(x0 + 1, W)];
    vx[i] = (1-fy)*((1-fx)*a.x+fx*b.x)+fy*((1-fx)*c.x+fx*d.x);
    vy[i] = (1-fy)*((1-fx)*a.y+fx*b.y)+fy*((1-fx)*c.y+fx*d.y);
}

__global__ void project(cufftComplex *vx, cufftComplex *vy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= F) return;
    int kx = i % (W/2+1), row = i / (W/2+1);
    int ky = row > H/2 ? row-H : row;
    float k2 = float(kx*kx + ky*ky), factor = 1.0f/(1.0f + viscosity*dt*k2);
    float2 a = vx[i], b = vy[i];
    a.x *= factor; a.y *= factor; b.x *= factor; b.y *= factor;
    if (k2 > 0) {
        float real = (kx*a.x + ky*b.x)/k2, imag = (kx*a.y + ky*b.y)/k2;
        a.x -= kx*real; a.y -= kx*imag;
        b.x -= ky*real; b.y -= ky*imag;
    }
    vx[i] = a; vy[i] = b;
}

__global__ void move(const float *vx, const float *vy, float2 *particles) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float2 p = particles[i];
    int x = min(int(p.x*W), W-1), y = min(int(p.y*H), H-1);
    p.x += dt * vx[y*W+x] / N;
    p.y += dt * vy[y*W+x] / N;
    p.x -= floorf(p.x); p.y -= floorf(p.y);
    particles[i] = p;
}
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
        std::vector<float2> velocity(N), particles(N);
        for (int i = 0; i < N; ++i) {
            float y = (i / W + 0.5f) / H;
            velocity[i] = make_float2(0.12f + 0.04f*std::cos(2*pi*(i/W)/H), 0);
            particles[i] = make_float2((i % W == W-1) ? 0.99f : (i%W+0.5f)/W, y);
        }
        Buffer<float2> dv(N), dp(N);
        Buffer<float> vx(N), vy(N);
        Buffer<cufftComplex> fx(F), fy(F);
        std::vector<cufftComplex> spectrumX(F), spectrumY(F);
        const int parallel = 4*(W/2+1)+3, perpendicular = (H-4)*(W/2+1)+3;
        spectrumX[0] = make_float2(2, 1);
        spectrumX[parallel] = make_float2(3, 6);
        spectrumY[parallel] = make_float2(4, 8);
        spectrumX[perpendicular] = make_float2(4, 8);
        spectrumY[perpendicular] = make_float2(3, 6);
        check(cudaMemcpy(fx.p, spectrumX.data(), F*sizeof(cufftComplex), cudaMemcpyHostToDevice));
        check(cudaMemcpy(fy.p, spectrumY.data(), F*sizeof(cufftComplex), cudaMemcpyHostToDevice));
        project<<<(F+127)/128, 128>>>(fx.p, fy.p); check(cudaGetLastError());
        check(cudaMemcpy(spectrumX.data(), fx.p, F*sizeof(cufftComplex), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(spectrumY.data(), fy.p, F*sizeof(cufftComplex), cudaMemcpyDeviceToHost));
        float factor = 1.0f/(1.0f + viscosity*dt*25.0f);
        auto near = [](float a, float b) { return std::isfinite(a) && std::fabs(a-b) < 1e-5f; };
        if (!near(spectrumX[0].x, 2) || !near(spectrumX[0].y, 1) ||
            !near(spectrumX[parallel].x, 0) || !near(spectrumX[parallel].y, 0) ||
            !near(spectrumY[parallel].x, 0) || !near(spectrumY[parallel].y, 0) ||
            !near(spectrumX[perpendicular].x, 4*factor) ||
            !near(spectrumX[perpendicular].y, 8*factor) ||
            !near(spectrumY[perpendicular].x, 3*factor) ||
            !near(spectrumY[perpendicular].y, 6*factor))
            throw std::runtime_error("spectral projection reference mismatch");
        check(cudaMemcpy(dv.p, velocity.data(), N*sizeof(float2), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dp.p, particles.data(), N*sizeof(float2), cudaMemcpyHostToDevice));
        advect<<<(N+127)/128, 128>>>(dv.p, vx.p, vy.p); check(cudaGetLastError());
        Plans plans;
        checkfft(cufftPlan2d(&plans.forward, H, W, CUFFT_R2C));
        checkfft(cufftPlan2d(&plans.inverse, H, W, CUFFT_C2R));
        checkfft(cufftExecR2C(plans.forward, vx.p, fx.p));
        checkfft(cufftExecR2C(plans.forward, vy.p, fy.p));
        project<<<(F+127)/128, 128>>>(fx.p, fy.p); check(cudaGetLastError());
        checkfft(cufftExecC2R(plans.inverse, fx.p, vx.p));
        checkfft(cufftExecC2R(plans.inverse, fy.p, vy.p));
        move<<<(N+127)/128, 128>>>(vx.p, vy.p, dp.p); check(cudaGetLastError());
        std::vector<float> output(N), outy(N);
        std::vector<float2> moved(N);
        check(cudaMemcpy(output.data(), vx.p, N*sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(outy.data(), vy.p, N*sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(moved.data(), dp.p, N*sizeof(float2), cudaMemcpyDeviceToHost));
        for (int i = 0; i < N; ++i) {
            float expected = 0.12f + 0.04f*std::cos(2*pi*(i/W)/H)/(1+viscosity*dt);
            float x = particles[i].x + dt*expected; x -= std::floor(x);
            if (!near(output[i]/N, expected) || !near(outy[i]/N, 0) ||
                !near(moved[i].x, x) || !near(moved[i].y, particles[i].y))
                throw std::runtime_error("fluid or particle reference mismatch at " + std::to_string(i));
        }
        std::puts("PASS: headless fluid advection, cuFFT diffusion/projection and particle step");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1;
    }
}

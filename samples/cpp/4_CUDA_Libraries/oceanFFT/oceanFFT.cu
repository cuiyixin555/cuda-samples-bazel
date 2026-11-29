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
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "oceanFFT.h"

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
constexpr int kWidth = 16;
constexpr int kCount = kWidth * kWidth;
constexpr float kPatchSize = 100.0f;
constexpr float kWindSpeed = 100.0f;
constexpr float kWindDirection = 1.0471975512f;
constexpr float kPhillipsScale = 1.0e-7f;
constexpr float kTime = 1.25f;
constexpr float kPi = 3.14159265358979323846f;

bool check(cudaError_t status, const char* operation)
{
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return false;
}

bool check_fft(cufftResult status, const char* operation)
{
    if (status == CUFFT_SUCCESS) return true;
    std::fprintf(stderr, "%s failed (cuFFT status %d)\n", operation, static_cast<int>(status));
    return false;
}

float phillips(float kx, float ky)
{
    const float k2 = kx * kx + ky * ky;
    if (k2 == 0.0f) return 0.0f;
    const float length = k2 * (kWindSpeed * kWindSpeed / 9.81f) *
                         (kWindSpeed * kWindSpeed / 9.81f);
    const float inverse_k = 1.0f / std::sqrt(k2);
    const float wind_dot = kx * inverse_k * std::cos(kWindDirection) +
                           ky * inverse_k * std::sin(kWindDirection);
    float value = kPhillipsScale * std::exp(-1.0f / length) / (k2 * k2) *
                  wind_dot * wind_dot;
    if (wind_dot < 0.0f) value *= 0.07f;
    return value;
}

std::uint32_t mix(std::uint32_t value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

float gaussian(int index, int lane)
{
    const std::uint32_t first = mix(static_cast<std::uint32_t>(index * 2 + lane + 0x1234));
    const std::uint32_t second = mix(static_cast<std::uint32_t>(index * 2 + lane + 0x9876));
    const float u1 = (static_cast<float>(first) + 1.0f) / 4294967296.0f;
    const float u2 = static_cast<float>(second) / 4294967296.0f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * kPi * u2);
}

std::vector<float2> make_initial_spectrum()
{
    std::vector<float2> h0(kCount);
    const float factor = 2.0f * kPi / kPatchSize;
    for (int y = 0; y < kWidth; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const float kx = (x - kWidth / 2.0f) * factor;
            const float ky = (y - kWidth / 2.0f) * factor;
            const float amplitude = std::sqrt(phillips(kx, ky) * 0.5f);
            const int index = y * kWidth + x;
            h0[index] = make_float2(gaussian(index, 0) * amplitude,
                                    gaussian(index, 1) * amplitude);
        }
    }
    return h0;
}

__global__ void make_evolved_spectrum(const float2* h0, float2* evolved)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kWidth || y >= kWidth) return;
    const int mirror_x = (kWidth - x) % kWidth;
    const int mirror_y = (kWidth - y) % kWidth;
    const int index = y * kWidth + x;
    const float factor = 2.0f * kPi / kPatchSize;
    const float kx = (x - kWidth / 2.0f) * factor;
    const float ky = (y - kWidth / 2.0f) * factor;
    const float omega = sqrtf(9.81f * sqrtf(kx * kx + ky * ky));
    const float angle = omega * kTime;
    const float c = cosf(angle), s = sinf(angle);
    const float c2 = cosf(-angle), s2 = sinf(-angle);
    const float2 a = h0[index];
    const float2 b = h0[mirror_y * kWidth + mirror_x];
    const float real_b = b.x;
    const float imag_b = -b.y;
    evolved[index] = make_float2(a.x * c - a.y * s + real_b * c2 - imag_b * s2,
                                 a.x * s + a.y * c + real_b * s2 + imag_b * c2);
}

__global__ void center_heightfield(const float2* spatial, float* height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= kWidth || y >= kWidth) return;
    const float sign = ((x + y) & 1) ? -1.0f : 1.0f;
    height[y * kWidth + x] = spatial[y * kWidth + x].x * sign / kCount;
}

std::vector<float> cpu_reference(const std::vector<float2>& h0)
{
    std::vector<float2> evolved(kCount);
    const float factor = 2.0f * kPi / kPatchSize;
    for (int y = 0; y < kWidth; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const int mirror_x = (kWidth - x) % kWidth;
            const int mirror_y = (kWidth - y) % kWidth;
            const float kx = (x - kWidth / 2.0f) * factor;
            const float ky = (y - kWidth / 2.0f) * factor;
            const float omega = std::sqrt(9.81f * std::sqrt(kx * kx + ky * ky));
            const float angle = omega * kTime;
            const float c = std::cos(angle), s = std::sin(angle);
            const float2 a = h0[y * kWidth + x];
            const float2 b = h0[mirror_y * kWidth + mirror_x];
            evolved[y * kWidth + x] = make_float2(
                a.x * c - a.y * s + b.x * c - b.y * s,
                a.x * s + a.y * c - b.y * c - b.x * s);
        }
    }

    std::vector<float> height(kCount, 0.0f);
    for (int y = 0; y < kWidth; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            double real = 0.0;
            for (int ky = 0; ky < kWidth; ++ky) {
                for (int kx = 0; kx < kWidth; ++kx) {
                    const float2 value = evolved[ky * kWidth + kx];
                    const double angle = 2.0 * static_cast<double>(kPi) *
                        (static_cast<double>(kx * x + ky * y) / kWidth);
                    real += value.x * std::cos(angle) - value.y * std::sin(angle);
                }
            }
            const float sign = ((x + y) & 1) ? -1.0f : 1.0f;
            height[y * kWidth + x] = static_cast<float>(real * sign / kCount);
        }
    }
    return height;
}
}  // namespace

int run_ocean_fft()
{
    int devices = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&devices);
    if (device_status == cudaErrorNoDevice || device_status == cudaErrorInsufficientDriver ||
        (device_status == cudaSuccess && devices == 0)) {
        std::puts("SKIP: no CUDA device is available for cuFFT ocean sample");
        return 77;
    }
    if (!check(device_status, "cudaGetDeviceCount")) return 1;

    const auto h0 = make_initial_spectrum();
    float2 *device_h0 = nullptr, *device_evolved = nullptr;
    float* device_height = nullptr;
    cufftHandle plan{};
    bool ok = check(cudaMalloc(&device_h0, kCount * sizeof(float2)), "cudaMalloc(h0)") &&
              check(cudaMalloc(&device_evolved, kCount * sizeof(float2)), "cudaMalloc(evolved)") &&
              check(cudaMalloc(&device_height, kCount * sizeof(float)), "cudaMalloc(height)") &&
              check(cudaMemcpy(device_h0, h0.data(), kCount * sizeof(float2), cudaMemcpyHostToDevice),
                    "cudaMemcpy(h0)") &&
              check_fft(cufftPlan2d(&plan, kWidth, kWidth, CUFFT_C2C), "cufftPlan2d");
    if (ok) {
        const dim3 block(8, 8);
        const dim3 grid((kWidth + block.x - 1) / block.x, (kWidth + block.y - 1) / block.y);
        make_evolved_spectrum<<<grid, block>>>(device_h0, device_evolved);
        ok = check(cudaGetLastError(), "spectrum kernel") &&
             check_fft(cufftExecC2C(plan, device_evolved, device_evolved, CUFFT_INVERSE), "cufftExecC2C");
        if (ok) {
            center_heightfield<<<grid, block>>>(device_evolved, device_height);
            ok = check(cudaGetLastError(), "heightfield kernel");
        }
    }
    std::vector<float> result(kCount);
    if (ok) {
        ok = check(cudaMemcpy(result.data(), device_height, kCount * sizeof(float), cudaMemcpyDeviceToHost),
                   "cudaMemcpy(height)");
    }
    if (plan) cufftDestroy(plan);
    if (device_height) cudaFree(device_height);
    if (device_evolved) cudaFree(device_evolved);
    if (device_h0) cudaFree(device_h0);
    if (!ok) return 1;

    const auto reference = cpu_reference(h0);
    double max_error = 0.0, max_magnitude = 0.0;
    for (int i = 0; i < kCount; ++i) {
        max_error = std::max(max_error, std::fabs(static_cast<double>(result[i]) - reference[i]));
        max_magnitude = std::max(max_magnitude, std::fabs(static_cast<double>(reference[i])));
    }
    const double tolerance = 2.0e-4 * max_magnitude + 2.0e-7;
    std::printf("Ocean FFT: max absolute error = %.3e (tolerance %.3e)\n", max_error, tolerance);
    return max_error <= tolerance ? 0 : 1;
}

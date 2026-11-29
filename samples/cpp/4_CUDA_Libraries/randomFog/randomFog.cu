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

#include "randomFog.h"

#include <cuda_runtime.h>
#include <curand.h>

#include <cstdio>
#include <vector>

namespace {

constexpr unsigned int kPointCount = 1u << 16;

bool checkCuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
    return false;
}

bool checkCurand(curandStatus_t status, const char *operation)
{
    if (status == CURAND_STATUS_SUCCESS) return true;
    std::fprintf(stderr, "%s failed: CURAND status %d\n", operation, static_cast<int>(status));
    return false;
}

bool generatePoints(curandRngType_t type, const char *label, unsigned int seed)
{
    curandGenerator_t generator = nullptr;
    float *device_samples = nullptr;
    const unsigned int sample_count = kPointCount * 3;
    bool ok = checkCurand(curandCreateGenerator(&generator, type), "curandCreateGenerator");
    if (ok && type == CURAND_RNG_PSEUDO_XORWOW) {
        ok = checkCurand(curandSetPseudoRandomGeneratorSeed(generator, seed), "set CURAND seed");
    }
    if (ok && type != CURAND_RNG_PSEUDO_XORWOW) {
        ok = checkCurand(curandSetQuasiRandomGeneratorDimensions(generator, 3), "set Sobol dimensions");
    }
    if (ok) {
        ok = checkCuda(cudaMalloc(&device_samples, sample_count * sizeof(float)), "cudaMalloc");
    }
    if (ok) {
        ok = checkCurand(curandGenerateUniform(generator, device_samples, sample_count), "curandGenerateUniform") &&
             checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    }
    std::vector<float> samples(sample_count);
    if (ok) {
        ok = checkCuda(cudaMemcpy(samples.data(), device_samples, sample_count * sizeof(float),
                                  cudaMemcpyDeviceToHost), "cudaMemcpy");
    }
    if (ok) {
        double radius_sum = 0.0;
        float min_coord = 1.0f;
        float max_coord = 0.0f;
        constexpr float kPi = 3.14159265358979323846f;
        for (unsigned int point = 0; point < kPointCount; ++point) {
            const float radius = cbrtf(samples[point]);
            const float azimuth = samples[kPointCount + point] * 2.0f * kPi;
            const float latitude = asinf(samples[2 * kPointCount + point] * 2.0f - 1.0f);
            const float radial_xy = radius * fabsf(cosf(latitude));
            const float x = radial_xy * cosf(azimuth);
            const float y = radial_xy * sinf(azimuth);
            const float z = radius * sinf(latitude);
            const float radius_squared = x * x + y * y + z * z;
            radius_sum += sqrtf(radius_squared);
            if (x < min_coord) min_coord = x;
            if (y < min_coord) min_coord = y;
            if (z < min_coord) min_coord = z;
            if (x > max_coord) max_coord = x;
            if (y > max_coord) max_coord = y;
            if (z > max_coord) max_coord = z;
            if (radius_squared > 1.00001f) ok = false;
        }
        std::printf("%s: %u points in unit sphere; mean radius %.4f; coordinate bounds [%.3f, %.3f]\n",
                    label, kPointCount, radius_sum / kPointCount, min_coord, max_coord);
        ok = ok && min_coord >= -1.0f && max_coord <= 1.0f;
    }
    if (device_samples) cudaFree(device_samples);
    if (generator) curandDestroyGenerator(generator);
    return ok;
}

}  // namespace

int run_random_fog()
{
    int device_count = 0;
    if (!checkCuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount")) return 1;
    if (device_count == 0) {
        std::puts("SKIP: no CUDA device is available for CURAND.");
        return 77;
    }
    const bool pseudo_ok = generatePoints(CURAND_RNG_PSEUDO_XORWOW, "CURAND XORWOW", 1234);
    const bool quasi_ok = generatePoints(CURAND_RNG_QUASI_SOBOL32, "CURAND Sobol", 0);
    return pseudo_ok && quasi_ok ? 0 : 1;
}

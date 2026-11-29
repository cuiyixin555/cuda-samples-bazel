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

#include "libcuxxRandom.h"

#include <cuda_runtime.h>
#include <cuda/random>
#include <cuda/std/random>

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

constexpr int kThreads = 128;
constexpr int kBlocks = 32;
constexpr int kSamplesPerThread = 128;

__global__ void drawSamples(unsigned long long seed, int samples_per_thread,
                            float *uniform, float *normal, int *poisson, int *bernoulli)
{
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int thread_count = gridDim.x * blockDim.x;
    cuda::pcg64 engine(seed + static_cast<unsigned long long>(thread_id));
    cuda::std::uniform_real_distribution<float> uniform_distribution(0.0f, 1.0f);
    cuda::std::normal_distribution<float> normal_distribution(0.0f, 1.0f);
    cuda::std::poisson_distribution<int> poisson_distribution(4.0);
    cuda::std::bernoulli_distribution bernoulli_distribution(0.25);
    cuda::std::philox4x32 philox(static_cast<cuda::std::uint32_t>(seed + 17 + thread_id));
    for (int i = 0; i < samples_per_thread; ++i) {
        const int index = i * thread_count + thread_id;
        uniform[index] = uniform_distribution(engine);
        normal[index] = normal_distribution(engine);
        poisson[index] = poisson_distribution(engine);
        bernoulli[index] = bernoulli_distribution(philox) ? 1 : 0;
    }
}

bool checkCuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
    return false;
}

template <typename T>
void printSummary(const std::vector<T> &values, const char *label)
{
    double sum = 0.0;
    for (T value : values) sum += static_cast<double>(value);
    const double mean = sum / values.size();
    double squared_error = 0.0;
    for (T value : values) {
        const double delta = static_cast<double>(value) - mean;
        squared_error += delta * delta;
    }
    std::printf("%-20s n=%zu mean=%.4f variance=%.4f\n",
                label, values.size(), mean, squared_error / (values.size() - 1));
}

}  // namespace

int run_libcuxx_random()
{
    int device_count = 0;
    if (!checkCuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount")) return 1;
    if (device_count == 0) {
        std::puts("SKIP: no CUDA device is available for CCCL random.");
        return 77;
    }
    const int thread_count = kThreads * kBlocks;
    const size_t count = static_cast<size_t>(thread_count) * kSamplesPerThread;
    float *device_uniform = nullptr, *device_normal = nullptr;
    int *device_poisson = nullptr, *device_bernoulli = nullptr;
    bool ok = checkCuda(cudaMalloc(&device_uniform, count * sizeof(float)), "cudaMalloc(uniform)") &&
              checkCuda(cudaMalloc(&device_normal, count * sizeof(float)), "cudaMalloc(normal)") &&
              checkCuda(cudaMalloc(&device_poisson, count * sizeof(int)), "cudaMalloc(poisson)") &&
              checkCuda(cudaMalloc(&device_bernoulli, count * sizeof(int)), "cudaMalloc(bernoulli)");
    if (ok) {
        drawSamples<<<kBlocks, kThreads>>>(0xC0FFEE00ULL, kSamplesPerThread,
                                           device_uniform, device_normal, device_poisson, device_bernoulli);
        ok = checkCuda(cudaGetLastError(), "drawSamples launch") &&
             checkCuda(cudaDeviceSynchronize(), "drawSamples synchronize");
    }
    std::vector<float> uniform(count), normal(count);
    std::vector<int> poisson(count), bernoulli(count);
    if (ok) {
        ok = checkCuda(cudaMemcpy(uniform.data(), device_uniform, count * sizeof(float), cudaMemcpyDeviceToHost),
                       "copy uniform") &&
             checkCuda(cudaMemcpy(normal.data(), device_normal, count * sizeof(float), cudaMemcpyDeviceToHost),
                       "copy normal") &&
             checkCuda(cudaMemcpy(poisson.data(), device_poisson, count * sizeof(int), cudaMemcpyDeviceToHost),
                       "copy poisson") &&
             checkCuda(cudaMemcpy(bernoulli.data(), device_bernoulli, count * sizeof(int), cudaMemcpyDeviceToHost),
                       "copy bernoulli");
    }
    if (ok) {
        printSummary(uniform, "uniform(0,1)");
        printSummary(normal, "normal(0,1)");
        printSummary(poisson, "poisson(lambda=4)");
        size_t successes = 0;
        for (int value : bernoulli) successes += static_cast<size_t>(value);
        std::printf("%-20s n=%zu p(1)=%.4f\n", "bernoulli(p=0.25)", count,
                    static_cast<double>(successes) / count);
        for (float value : uniform) {
            if (!(value >= 0.0f && value <= 1.0f)) {
                std::fprintf(stderr, "Uniform sample outside [0,1].\n");
                ok = false;
                break;
            }
        }
    }
    if (device_uniform) cudaFree(device_uniform);
    if (device_normal) cudaFree(device_normal);
    if (device_poisson) cudaFree(device_poisson);
    if (device_bernoulli) cudaFree(device_bernoulli);
    return ok ? 0 : 1;
}

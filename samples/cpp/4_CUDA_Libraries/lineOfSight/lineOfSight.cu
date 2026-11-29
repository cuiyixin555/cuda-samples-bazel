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
 * DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "lineOfSight.h"

#include <cuda_runtime.h>

#include <thrust/device_vector.h>
#include <thrust/scan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
using Visibility = unsigned char;

struct Ray {
    float3 origin;
    float2 direction;
    int length;
    float inverse_length;
};

bool cuda_ok(cudaError_t status, const char* operation)
{
    if (status == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
    return false;
}

__host__ __device__ float2 location_at(const Ray& ray, int step)
{
    const float fraction = step * ray.inverse_length;
    return make_float2(ray.origin.x + ray.direction.x * fraction,
                       ray.origin.y + ray.direction.y * fraction);
}

__host__ __device__ float view_angle(const Ray& ray, float2 location, float height)
{
    const float dx = location.x - ray.origin.x;
    const float dy = location.y - ray.origin.y;
    return atanf((height - ray.origin.z) / sqrtf(dx * dx + dy * dy));
}

__global__ void compute_angles(Ray ray, float* angles, cudaTextureObject_t height_texture)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < ray.length) {
        const float2 location = location_at(ray, index + 1);
        angles[index] = view_angle(ray, location,
                                   tex2D<float>(height_texture, location.x, location.y));
    }
}

__global__ void compute_visibility(const float* angles, const float* max_angles,
                                   int count, Visibility* visibility)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        visibility[index] = static_cast<Visibility>(max_angles[index] <= angles[index]);
    }
}

std::vector<Visibility> reference_visibility(const std::vector<float>& height,
                                             int width, const Ray& ray)
{
    std::vector<Visibility> result(ray.length);
    float maximum_angle = asinf(-1.0f);
    for (int i = 0; i < ray.length; ++i) {
        const float2 location = location_at(ray, i + 1);
        const int x = static_cast<int>(floorf(location.x));
        const int y = static_cast<int>(floorf(location.y));
        const float angle = view_angle(ray, location, height[y * width + x]);
        result[i] = static_cast<Visibility>(angle > maximum_angle);
        maximum_angle = std::max(maximum_angle, angle);
    }
    return result;
}

class HeightTexture {
public:
    HeightTexture() : array_(nullptr), texture_(0) {}
    ~HeightTexture()
    {
        if (texture_ != 0) {
            cudaDestroyTextureObject(texture_);
        }
        if (array_ != nullptr) {
            cudaFreeArray(array_);
        }
    }

    bool initialize(const float* height, int width, int height_rows)
    {
        const cudaChannelFormatDesc channel = cudaCreateChannelDesc<float>();
        if (!cuda_ok(cudaMallocArray(&array_, &channel, width, height_rows),
                     "allocate height texture array") ||
            !cuda_ok(cudaMemcpy2DToArray(array_, 0, 0, height, width * sizeof(float),
                                         width * sizeof(float), height_rows,
                                         cudaMemcpyHostToDevice), "copy height map")) {
            return false;
        }
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = array_;
        cudaTextureDesc description{};
        description.normalizedCoords = false;
        description.filterMode = cudaFilterModePoint;
        description.addressMode[0] = cudaAddressModeClamp;
        description.addressMode[1] = cudaAddressModeClamp;
        description.readMode = cudaReadModeElementType;
        return cuda_ok(cudaCreateTextureObject(&texture_, &resource, &description, nullptr),
                       "create height texture");
    }

    cudaTextureObject_t get() const { return texture_; }

private:
    cudaArray_t array_;
    cudaTextureObject_t texture_;
};

bool run_gpu(const std::vector<float>& height, int width, int rows, const Ray& ray)
{
    HeightTexture texture;
    if (!texture.initialize(height.data(), width, rows)) {
        return false;
    }
    thrust::device_vector<float> angles(ray.length);
    thrust::device_vector<float> maxima(ray.length);
    thrust::device_vector<Visibility> visibility(ray.length);
    constexpr int block_size = 128;
    const int blocks = (ray.length + block_size - 1) / block_size;
    compute_angles<<<blocks, block_size>>>(ray, thrust::raw_pointer_cast(angles.data()),
                                          texture.get());
    if (!cuda_ok(cudaGetLastError(), "launch angle kernel")) {
        return false;
    }
    thrust::inclusive_scan(angles.begin(), angles.end(), maxima.begin(), thrust::maximum<float>());
    compute_visibility<<<blocks, block_size>>>(thrust::raw_pointer_cast(angles.data()),
                                               thrust::raw_pointer_cast(maxima.data()),
                                               ray.length,
                                               thrust::raw_pointer_cast(visibility.data()));
    if (!cuda_ok(cudaGetLastError(), "launch visibility kernel") ||
        !cuda_ok(cudaDeviceSynchronize(), "synchronize line-of-sight kernels")) {
        return false;
    }

    const std::vector<Visibility> actual(visibility.begin(), visibility.end());
    const std::vector<Visibility> expected = reference_visibility(height, width, ray);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "Visibility mismatch at ray step %zu: GPU %u, CPU %u\n",
                         i + 1, static_cast<unsigned>(actual[i]),
                         static_cast<unsigned>(expected[i]));
            return false;
        }
    }
    std::printf("Validated visibility at %zu ray points on a %d x %d height field\n",
                expected.size(), width, rows);
    return true;
}
}  // namespace

int run_line_of_sight()
{
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && count == 0)) {
        std::puts("SKIP: no usable CUDA device for line-of-sight sample");
        return 77;
    }
    if (!cuda_ok(status, "cudaGetDeviceCount") || !cuda_ok(cudaSetDevice(0), "cudaSetDevice")) {
        return 1;
    }

    constexpr int width = 96;
    constexpr int rows = 32;
    std::vector<float> height(width * rows);
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < width; ++x) {
            const float amplitude = 0.1f * (x + y);
            const float period = 2.0f + amplitude;
            height[y * width + x] =
                amplitude * (sinf(sqrtf(static_cast<float>(x * x + y * y)) *
                                  2.0f * 3.1416f / period) + 1.0f);
        }
    }

    const int direction_x = width - 1;
    const int direction_y = rows - 1;
    Ray ray{};
    ray.origin = make_float3(0.0f, 0.0f, 2.0f);
    ray.direction = make_float2(static_cast<float>(direction_x),
                                static_cast<float>(direction_y));
    ray.length = std::max(direction_x, direction_y);
    ray.inverse_length = 1.0f / ray.length;
    return run_gpu(height, width, rows, ray) ? 0 : 1;
}

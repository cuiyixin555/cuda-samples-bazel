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

#include "bindlessTexture.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
constexpr unsigned kImageSide = 64;
constexpr unsigned kAtlasSide = 4;
constexpr unsigned kOutputSide = 128;
constexpr unsigned kImageCount = 3;

void check(cudaError_t status, const char *what)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

__global__ void downsampleMip(cudaSurfaceObject_t dst, cudaTextureObject_t src, int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float u0 = (2.0f * x + 0.5f) / (2.0f * width);
    const float v0 = (2.0f * y + 0.5f) / (2.0f * height);
    const float du = 1.0f / (2.0f * width);
    const float dv = 1.0f / (2.0f * height);
    const float4 a = tex2D<float4>(src, u0, v0);
    const float4 b = tex2D<float4>(src, u0 + du, v0);
    const float4 c = tex2D<float4>(src, u0, v0 + dv);
    const float4 d = tex2D<float4>(src, u0 + du, v0 + dv);
    const float4 color = make_float4((a.x + b.x + c.x + d.x) * 63.75f,
                                     (a.y + b.y + c.y + d.y) * 63.75f,
                                     (a.z + b.z + c.z + d.z) * 63.75f,
                                     (a.w + b.w + c.w + d.w) * 63.75f);
    surf2Dwrite(make_uchar4((unsigned char)(color.x + 0.5f),
                            (unsigned char)(color.y + 0.5f),
                            (unsigned char)(color.z + 0.5f),
                            (unsigned char)(color.w + 0.5f)),
                dst,
                x * sizeof(uchar4),
                y);
}

__global__ void renderAtlas(cudaTextureObject_t atlas, uchar4 *output, unsigned width, unsigned height)
{
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float u = (x + 0.5f) / width;
    const float v = (y + 0.5f) / height;
    const uint2 encoded = tex2D<uint2>(atlas, u, v);
    const cudaTextureObject_t texture =
        (static_cast<cudaTextureObject_t>(encoded.x)) |
        (static_cast<cudaTextureObject_t>(encoded.y) << 32);
    const float4 color = tex2DLod<float4>(texture, u, v, 1.0f);
    output[y * width + x] = make_uchar4((unsigned char)(color.x * 255.0f + 0.5f),
                                        (unsigned char)(color.y * 255.0f + 0.5f),
                                        (unsigned char)(color.z * 255.0f + 0.5f),
                                        (unsigned char)(color.w * 255.0f + 0.5f));
}

struct Texture {
    cudaMipmappedArray_t mipmap = nullptr;
    cudaTextureObject_t object = 0;
};

void destroy(Texture &image)
{
    if (image.object) cudaDestroyTextureObject(image.object);
    if (image.mipmap) cudaFreeMipmappedArray(image.mipmap);
    image = {};
}

void createTexture(Texture &image, unsigned index)
{
    constexpr unsigned levels = 7;
    const cudaChannelFormatDesc channel = cudaCreateChannelDesc<uchar4>();
    check(cudaMallocMipmappedArray(&image.mipmap,
                                  &channel,
                                  make_cudaExtent(kImageSide, kImageSide, 0),
                                  levels,
                                  cudaArraySurfaceLoadStore),
          "allocate mipmap array");

    std::vector<uchar4> pixels(kImageSide * kImageSide);
    const unsigned char value = static_cast<unsigned char>(32 + index * 80);
    for (auto &pixel : pixels) pixel = make_uchar4(value, value, value, 255);

    cudaArray_t level = nullptr;
    check(cudaGetMipmappedArrayLevel(&level, image.mipmap, 0), "get base mip level");
    check(cudaMemcpy2DToArray(level,
                              0,
                              0,
                              pixels.data(),
                              kImageSide * sizeof(uchar4),
                              kImageSide * sizeof(uchar4),
                              kImageSide,
                              cudaMemcpyHostToDevice),
          "upload base mip level");

    unsigned width = kImageSide;
    unsigned height = kImageSide;
    for (unsigned mip = 1; mip < levels; ++mip) {
        const unsigned dstWidth = width > 1 ? width / 2 : 1;
        const unsigned dstHeight = height > 1 ? height / 2 : 1;
        cudaArray_t srcArray = nullptr;
        cudaArray_t dstArray = nullptr;
        check(cudaGetMipmappedArrayLevel(&srcArray, image.mipmap, mip - 1), "get source mip level");
        check(cudaGetMipmappedArrayLevel(&dstArray, image.mipmap, mip), "get destination mip level");

        cudaResourceDesc srcResource{};
        srcResource.resType = cudaResourceTypeArray;
        srcResource.res.array.array = srcArray;
        cudaTextureDesc srcDesc{};
        srcDesc.normalizedCoords = 1;
        srcDesc.filterMode = cudaFilterModeLinear;
        srcDesc.addressMode[0] = cudaAddressModeClamp;
        srcDesc.addressMode[1] = cudaAddressModeClamp;
        srcDesc.readMode = cudaReadModeNormalizedFloat;
        cudaTextureObject_t srcObject = 0;
        check(cudaCreateTextureObject(&srcObject, &srcResource, &srcDesc, nullptr), "create mip input texture");

        cudaResourceDesc dstResource{};
        dstResource.resType = cudaResourceTypeArray;
        dstResource.res.array.array = dstArray;
        cudaSurfaceObject_t dstObject = 0;
        check(cudaCreateSurfaceObject(&dstObject, &dstResource), "create mip output surface");

        const dim3 block(16, 16);
        const dim3 grid((dstWidth + block.x - 1) / block.x, (dstHeight + block.y - 1) / block.y);
        downsampleMip<<<grid, block>>>(dstObject, srcObject, dstWidth, dstHeight);
        check(cudaGetLastError(), "launch mipmap kernel");
        check(cudaDeviceSynchronize(), "complete mipmap kernel");
        check(cudaDestroySurfaceObject(dstObject), "destroy mip output surface");
        check(cudaDestroyTextureObject(srcObject), "destroy mip input texture");
        width = dstWidth;
        height = dstHeight;
    }

    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeMipmappedArray;
    resource.res.mipmap.mipmap = image.mipmap;
    cudaTextureDesc descriptor{};
    descriptor.normalizedCoords = 1;
    descriptor.filterMode = cudaFilterModeLinear;
    descriptor.mipmapFilterMode = cudaFilterModeLinear;
    descriptor.maxMipmapLevelClamp = static_cast<float>(levels - 1);
    descriptor.addressMode[0] = cudaAddressModeClamp;
    descriptor.addressMode[1] = cudaAddressModeClamp;
    descriptor.readMode = cudaReadModeNormalizedFloat;
    check(cudaCreateTextureObject(&image.object, &resource, &descriptor, nullptr), "create bindless texture");
}
}  // namespace

int runBindlessTextureSample()
{
    Texture images[kImageCount];
    cudaArray_t atlasArray = nullptr;
    cudaTextureObject_t atlasObject = 0;
    uchar4 *deviceOutput = nullptr;
    int result = 1;

    try {
        for (unsigned i = 0; i < kImageCount; ++i) createTexture(images[i], i);

        std::vector<uint2> atlas(kAtlasSide * kAtlasSide);
        for (unsigned y = 0; y < kAtlasSide; ++y) {
            for (unsigned x = 0; x < kAtlasSide; ++x) {
                const cudaTextureObject_t object = images[(x + y) % kImageCount].object;
                atlas[y * kAtlasSide + x] =
                    make_uint2(static_cast<unsigned>(object), static_cast<unsigned>(object >> 32));
            }
        }

        const cudaChannelFormatDesc atlasChannel = cudaCreateChannelDesc<uint2>();
        check(cudaMallocArray(&atlasArray, &atlasChannel, kAtlasSide, kAtlasSide), "allocate atlas array");
        check(cudaMemcpy2DToArray(atlasArray,
                                  0,
                                  0,
                                  atlas.data(),
                                  kAtlasSide * sizeof(uint2),
                                  kAtlasSide * sizeof(uint2),
                                  kAtlasSide,
                                  cudaMemcpyHostToDevice),
              "upload handle atlas");

        cudaResourceDesc atlasResource{};
        atlasResource.resType = cudaResourceTypeArray;
        atlasResource.res.array.array = atlasArray;
        cudaTextureDesc atlasDesc{};
        atlasDesc.normalizedCoords = 1;
        atlasDesc.filterMode = cudaFilterModePoint;
        atlasDesc.addressMode[0] = cudaAddressModeClamp;
        atlasDesc.addressMode[1] = cudaAddressModeClamp;
        atlasDesc.readMode = cudaReadModeElementType;
        check(cudaCreateTextureObject(&atlasObject, &atlasResource, &atlasDesc, nullptr), "create handle atlas");

        const size_t pixelCount = kOutputSide * kOutputSide;
        check(cudaMalloc(&deviceOutput, pixelCount * sizeof(uchar4)), "allocate output image");
        const dim3 block(16, 16);
        const dim3 grid((kOutputSide + block.x - 1) / block.x, (kOutputSide + block.y - 1) / block.y);
        renderAtlas<<<grid, block>>>(atlasObject, deviceOutput, kOutputSide, kOutputSide);
        check(cudaGetLastError(), "launch bindless render");
        std::vector<uchar4> output(pixelCount);
        check(cudaMemcpy(output.data(), deviceOutput, pixelCount * sizeof(uchar4), cudaMemcpyDeviceToHost),
              "download rendered image");

        for (unsigned y = 0; y < kOutputSide; ++y) {
            for (unsigned x = 0; x < kOutputSide; ++x) {
                const unsigned tileX = x * kAtlasSide / kOutputSide;
                const unsigned tileY = y * kAtlasSide / kOutputSide;
                const unsigned image = (tileX + tileY) % kImageCount;
                const unsigned char expected = static_cast<unsigned char>(32 + image * 80);
                const uchar4 pixel = output[y * kOutputSide + x];
                if (pixel.x != expected || pixel.y != expected || pixel.z != expected || pixel.w != 255) {
                    throw std::runtime_error("rendered pixel did not match its atlas-selected texture");
                }
            }
        }
        std::printf("PASS: %zu pixels sampled through %u bindless mipmapped textures and checked\n",
                    pixelCount,
                    kImageCount);
        result = 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "bindlessTexture: %s\n", error.what());
    }

    if (deviceOutput) cudaFree(deviceOutput);
    if (atlasObject) cudaDestroyTextureObject(atlasObject);
    if (atlasArray) cudaFreeArray(atlasArray);
    for (auto &image : images) destroy(image);
    return result;
}

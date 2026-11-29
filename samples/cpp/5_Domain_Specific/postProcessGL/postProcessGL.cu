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

#include "postProcessGL.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int W = 37, H = 23, radius = 2;
constexpr float threshold = 0.6f, highlight = 1.5f;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> struct Buffer {
    T *p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};

__global__ void filter(const uchar4 *input, unsigned *output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float r = 0, g = 0, b = 0;
    int samples = 0;
    for (int dy = -radius; dy <= radius; ++dy)
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx*dx + dy*dy > radius*radius) continue;
            int sx = max(0, min(W-1, x+dx)), sy = max(0, min(H-1, y+dy));
            uchar4 pixel = input[sy*W+sx];
            float scale = (pixel.x+pixel.y+pixel.z)/(255.0f*3) > threshold ? highlight : 1.0f;
            r += pixel.x*scale; g += pixel.y*scale; b += pixel.z*scale; ++samples;
        }
    unsigned rr = (unsigned)fminf(r/samples, 255.0f);
    unsigned gg = (unsigned)fminf(g/samples, 255.0f);
    unsigned bb = (unsigned)fminf(b/samples, 255.0f);
    output[y*W+x] = rr | (gg<<8) | (bb<<16);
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
        std::vector<uchar4> input(W*H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                input[y*W+x] = make_uchar4((x*13+y*7)%256, (x*5+y*19)%256,
                                           (x*17+y*3)%256, 255);
        Buffer<uchar4> src(W*H);
        Buffer<unsigned> dst(W*H);
        check(cudaMemcpy(src.p, input.data(), input.size()*sizeof(uchar4), cudaMemcpyHostToDevice));
        dim3 block(16, 16), grid((W+15)/16, (H+15)/16);
        filter<<<grid, block>>>(src.p, dst.p); check(cudaGetLastError());
        std::vector<unsigned> result(W*H);
        check(cudaMemcpy(result.data(), dst.p, result.size()*sizeof(unsigned), cudaMemcpyDeviceToHost));
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float sum[3] = {};
                int n = 0;
                for (int oy = -radius; oy <= radius; ++oy) {
                    for (int ox = -radius; ox <= radius; ++ox) {
                        if (ox*ox+oy*oy > radius*radius) continue;
                        const auto pixel = input[std::clamp(y+oy, 0, H-1)*W + std::clamp(x+ox, 0, W-1)];
                        float scale = (pixel.x+pixel.y+pixel.z) > threshold*765 ? highlight : 1.0f;
                        sum[0] += pixel.x*scale; sum[1] += pixel.y*scale; sum[2] += pixel.z*scale; ++n;
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    int expected = int(std::min(sum[c]/n, 255.0f));
                    int actual = (result[y*W+x] >> (8*c)) & 255;
                    if (std::abs(expected-actual) > 1)
                        throw std::runtime_error("filter mismatch at " + std::to_string(x) + "," + std::to_string(y));
                }
            }
        }
        std::puts("PASS: headless disc convolution and highlight post-processing");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1;
    }
}

// MIT License
//
// Copyright (c) 2026 CUI Xin
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace cuda_tile_support {

inline void check(cudaError_t result, const char* expression,
                  const char* file, int line) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA runtime error at %s:%d: %s (%s)\n",
                     file, line, expression, cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

inline void check(CUresult result, const char* expression,
                  const char* file, int line) {
    if (result != CUDA_SUCCESS) {
        const char* name = nullptr;
        const char* description = nullptr;
        cuGetErrorName(result, &name);
        cuGetErrorString(result, &description);
        std::fprintf(stderr, "CUDA driver error at %s:%d: %s: %s (%s)\n",
                     file, line, expression,
                     name ? name : "unknown error",
                     description ? description : "no description");
        std::exit(EXIT_FAILURE);
    }
}

}  // namespace cuda_tile_support

#define checkCudaErrors(call) \
    ::cuda_tile_support::check((call), #call, __FILE__, __LINE__)

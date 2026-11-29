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

#include "ptxjit.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

namespace {
constexpr unsigned kThreads = 256;
constexpr unsigned kBlocks = 64;
constexpr unsigned kCount = kThreads * kBlocks;

const char kKernelPtx[] = R"ptx(
.version 7.0
.target sm_52
.address_size 64

.visible .entry myKernel(
    .param .u64 myKernel_param_0
)
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [myKernel_param_0];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r0, %r1, %r2, %r3;
    mul.wide.s32 %rd2, %r0, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r0;
    ret;
}
)ptx";

bool check(CUresult status, const char *operation)
{
    if (status == CUDA_SUCCESS) return true;
    const char *name = nullptr;
    const char *description = nullptr;
    cuGetErrorName(status, &name);
    cuGetErrorString(status, &description);
    std::fprintf(stderr,
                 "%s: %s (%s)\n",
                 operation,
                 name ? name : "CUDA error",
                 description ? description : "no description");
    return false;
}
}  // namespace

int runPtxJitSample()
{
    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "No CUDA device is available\n");
        return 1;
    }
    if (!check(cuInit(0), "initialize CUDA Driver API")) return 1;

    CUlinkState linker = nullptr;
    CUmodule module = nullptr;
    CUfunction kernel = nullptr;
    CUdeviceptr deviceData = 0;
    void *cubin = nullptr;
    size_t cubinSize = 0;
    int result = 1;
    char infoLog[4096] = {};
    char errorLog[4096] = {};
    float jitMilliseconds = 0.0f;
    CUjit_option options[] = {
        CU_JIT_WALL_TIME,
        CU_JIT_INFO_LOG_BUFFER,
        CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_ERROR_LOG_BUFFER,
        CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
    };
    void *optionValues[] = {
        &jitMilliseconds,
        infoLog,
        reinterpret_cast<void *>(sizeof(infoLog)),
        errorLog,
        reinterpret_cast<void *>(sizeof(errorLog)),
    };

    if (!check(cuLinkCreate(sizeof(options) / sizeof(options[0]), options, optionValues, &linker),
               "create JIT linker")) goto cleanup;
    if (!check(cuLinkAddData(linker,
                             CU_JIT_INPUT_PTX,
                             const_cast<char *>(kKernelPtx),
                             std::strlen(kKernelPtx) + 1,
                             "inline_kernel.ptx",
                             0,
                             nullptr,
                             nullptr),
               "add PTX input")) {
        std::fprintf(stderr, "%s\n", errorLog);
        goto cleanup;
    }

    if (!check(cuLinkComplete(linker, &cubin, &cubinSize), "complete JIT link")) {
        std::fprintf(stderr, "%s\n", errorLog);
        goto cleanup;
    }
    std::printf("PTX JIT completed in %.3f ms\n%s", jitMilliseconds, infoLog);
    if (!check(cuModuleLoadData(&module, cubin), "load JIT module") ||
        !check(cuModuleGetFunction(&kernel, module, "myKernel"), "find JIT kernel")) goto cleanup;
    if (cudaMalloc(reinterpret_cast<void **>(&deviceData), kCount * sizeof(int)) != cudaSuccess) {
        std::fprintf(stderr, "Runtime allocation failed\n");
        goto cleanup;
    }

    {
        void *arguments[] = {&deviceData};
        if (!check(cuLaunchKernel(kernel,
                                  kBlocks,
                                  1,
                                  1,
                                  kThreads,
                                  1,
                                  1,
                                  0,
                                  nullptr,
                                  arguments,
                                  nullptr),
                   "launch JIT kernel")) goto cleanup;
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "JIT kernel execution failed\n");
            goto cleanup;
        }
        int hostData[kCount];
        if (cudaMemcpy(hostData,
                       reinterpret_cast<const void *>(deviceData),
                       sizeof(hostData),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "Could not read JIT output\n");
            goto cleanup;
        }
        for (unsigned i = 0; i < kCount; ++i) {
            if (hostData[i] != static_cast<int>(i)) {
                std::fprintf(stderr, "JIT output mismatch at %u: %d\n", i, hostData[i]);
                goto cleanup;
            }
        }
    }
    std::printf("PASS: PTX JIT kernel produced %u checked values\n", kCount);
    result = 0;

cleanup:
    if (deviceData) cudaFree(reinterpret_cast<void *>(deviceData));
    if (module) cuModuleUnload(module);
    if (linker) cuLinkDestroy(linker);
    return result;
}

extern "C" __global__ void myKernel(int *data)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    data[tid] = tid;
}

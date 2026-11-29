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

#include "jitLto.h"

#include <cuda.h>
#include <nvJitLink.h>
#include <nvrtc.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr int kThreads = 128;
constexpr int kBlocks = 16;

const char *kKernelSource = R"(
extern __device__ float compute(float a, float x, float y);
extern "C" __global__ void saxpy(float a, const float *x, const float *y, float *out, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = compute(a, x[i], y[i]);
}
)";

const char *kComputeSource = R"(
__device__ float compute(float a, float x, float y) {
  return a * x + y;
}
)";

bool checkCuda(CUresult status, const char *call)
{
    if (status == CUDA_SUCCESS) {
        return true;
    }
    const char *name = nullptr;
    const char *message = nullptr;
    cuGetErrorName(status, &name);
    cuGetErrorString(status, &message);
    std::fprintf(stderr, "%s failed: %s (%s)\n", call, name ? name : "CUDA error",
                 message ? message : "unknown");
    return false;
}

bool compileLtoIr(const char *source, const char *name, std::vector<char> *ir)
{
    nvrtcProgram program = nullptr;
    nvrtcResult status = nvrtcCreateProgram(&program, source, name, 0, nullptr, nullptr);
    if (status != NVRTC_SUCCESS) {
        std::fprintf(stderr, "nvrtcCreateProgram failed: %s\n", nvrtcGetErrorString(status));
        return false;
    }
    const char *options[] = {"-dlto", "--relocatable-device-code=true"};
    status = nvrtcCompileProgram(program, 2, options);
    size_t log_size = 0;
    nvrtcGetProgramLogSize(program, &log_size);
    if (log_size > 1) {
        std::vector<char> log(log_size);
        nvrtcGetProgramLog(program, log.data());
        std::fputs(log.data(), status == NVRTC_SUCCESS ? stdout : stderr);
    }
    if (status != NVRTC_SUCCESS) {
        std::fprintf(stderr, "NVRTC compilation failed: %s\n", nvrtcGetErrorString(status));
        nvrtcDestroyProgram(&program);
        return false;
    }
    size_t ir_size = 0;
    status = nvrtcGetLTOIRSize(program, &ir_size);
    if (status == NVRTC_SUCCESS) {
        ir->resize(ir_size);
        status = nvrtcGetLTOIR(program, ir->data());
    }
    if (status != NVRTC_SUCCESS) {
        std::fprintf(stderr, "NVRTC LTO IR extraction failed: %s\n", nvrtcGetErrorString(status));
    }
    nvrtcDestroyProgram(&program);
    return status == NVRTC_SUCCESS;
}

}  // namespace

int run_jit_lto()
{
    CUresult cu_status = cuInit(0);
    if (cu_status != CUDA_SUCCESS) {
        std::puts("SKIP: CUDA driver initialization is unavailable.");
        return 77;
    }
    int device_count = 0;
    cu_status = cuDeviceGetCount(&device_count);
    if (!checkCuda(cu_status, "cuDeviceGetCount")) return 1;
    if (device_count == 0) {
        std::puts("SKIP: no CUDA device is available for nvJitLink execution.");
        return 77;
    }

    std::vector<char> kernel_ir;
    std::vector<char> compute_ir;
    if (!compileLtoIr(kKernelSource, "jitLto_kernel.cu", &kernel_ir) ||
        !compileLtoIr(kComputeSource, "jitLto_compute.cu", &compute_ir)) {
        return 1;
    }

    CUdevice device;
    CUcontext context = nullptr;
    CUmodule module = nullptr;
    CUfunction kernel = nullptr;
    CUctxCreateParams context_params = {};
    if (!checkCuda(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !checkCuda(cuCtxCreate(&context, &context_params, 0, device), "cuCtxCreate")) {
        return 1;
    }
    int major = 0, minor = 0;
    if (!checkCuda(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device),
                   "query compute capability") ||
        !checkCuda(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device),
                   "query compute capability")) {
        cuCtxDestroy(context);
        return 1;
    }
    const std::string arch = "-arch=sm_" + std::to_string(major * 10 + minor);
    const char *link_options[] = {"-lto", arch.c_str()};
    nvJitLinkHandle linker = nullptr;
    nvJitLinkResult link_status = nvJitLinkCreate(&linker, 2, link_options);
    if (link_status == NVJITLINK_SUCCESS) {
        link_status = nvJitLinkAddData(linker, NVJITLINK_INPUT_LTOIR, kernel_ir.data(),
                                       kernel_ir.size(), "kernel LTO IR");
    }
    if (link_status == NVJITLINK_SUCCESS) {
        link_status = nvJitLinkAddData(linker, NVJITLINK_INPUT_LTOIR, compute_ir.data(),
                                       compute_ir.size(), "compute LTO IR");
    }
    if (link_status == NVJITLINK_SUCCESS) {
        link_status = nvJitLinkComplete(linker);
    }
    if (link_status != NVJITLINK_SUCCESS) {
        std::fprintf(stderr, "nvJitLink failed with status %d\n", static_cast<int>(link_status));
        if (linker) nvJitLinkDestroy(&linker);
        cuCtxDestroy(context);
        return 1;
    }
    size_t cubin_size = 0;
    void *cubin = nullptr;
    if (nvJitLinkGetLinkedCubinSize(linker, &cubin_size) != NVJITLINK_SUCCESS ||
        cubin_size == 0 || !(cubin = std::malloc(cubin_size)) ||
        nvJitLinkGetLinkedCubin(linker, cubin) != NVJITLINK_SUCCESS) {
        std::fprintf(stderr, "Could not retrieve linked cubin from nvJitLink.\n");
        std::free(cubin);
        nvJitLinkDestroy(&linker);
        cuCtxDestroy(context);
        return 1;
    }
    nvJitLinkDestroy(&linker);

    bool ok = checkCuda(cuModuleLoadData(&module, cubin), "cuModuleLoadData") &&
              checkCuda(cuModuleGetFunction(&kernel, module, "saxpy"), "cuModuleGetFunction");
    std::free(cubin);
    if (!ok) {
        if (module) cuModuleUnload(module);
        cuCtxDestroy(context);
        return 1;
    }

    constexpr size_t n = kThreads * kBlocks;
    constexpr float alpha = 5.1f;
    std::vector<float> x(n), y(n), output(n);
    for (size_t i = 0; i < n; ++i) {
        x[i] = static_cast<float>(i);
        y[i] = static_cast<float>(i * 2);
    }
    CUdeviceptr dx = 0, dy = 0, dout = 0;
    const size_t bytes = n * sizeof(float);
    ok = checkCuda(cuMemAlloc(&dx, bytes), "cuMemAlloc(x)") &&
         checkCuda(cuMemAlloc(&dy, bytes), "cuMemAlloc(y)") &&
         checkCuda(cuMemAlloc(&dout, bytes), "cuMemAlloc(output)") &&
         checkCuda(cuMemcpyHtoD(dx, x.data(), bytes), "cuMemcpyHtoD(x)") &&
         checkCuda(cuMemcpyHtoD(dy, y.data(), bytes), "cuMemcpyHtoD(y)");
    if (ok) {
        void *args[] = {const_cast<float *>(&alpha), &dx, &dy, &dout, const_cast<size_t *>(&n)};
        ok = checkCuda(cuLaunchKernel(kernel, kBlocks, 1, 1, kThreads, 1, 1, 0, nullptr, args, nullptr),
                       "cuLaunchKernel") &&
             checkCuda(cuCtxSynchronize(), "cuCtxSynchronize") &&
             checkCuda(cuMemcpyDtoH(output.data(), dout, bytes), "cuMemcpyDtoH");
    }
    if (ok) {
        for (size_t i = 0; i < n; ++i) {
            const float expected = alpha * x[i] + y[i];
            if (std::fabs(output[i] - expected) > 1e-5f * (expected > 1.0f ? expected : 1.0f)) {
                std::fprintf(stderr, "SAXPY mismatch at %zu: got %g\n", i, output[i]);
                ok = false;
                break;
            }
        }
    }
    if (dx) cuMemFree(dx);
    if (dy) cuMemFree(dy);
    if (dout) cuMemFree(dout);
    cuModuleUnload(module);
    cuCtxDestroy(context);
    return ok ? 0 : 1;
}

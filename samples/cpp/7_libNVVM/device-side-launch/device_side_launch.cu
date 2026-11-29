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

#include "device_side_launch.h"
#include <cuda.h>
#include <nvvm.h>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Skip : std::runtime_error { using std::runtime_error::runtime_error; };

void check(CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS) return;
    const char* name = nullptr;
    const char* description = nullptr;
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &description);
    std::string message = std::string(operation) + ": " +
        (name ? name : "CUDA error") + " (" + (description ? description : "unknown") + ")";
    if (result == CUDA_ERROR_NO_DEVICE || result == CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER ||
        result == CUDA_ERROR_STUB_LIBRARY || result == CUDA_ERROR_SYSTEM_NOT_READY ||
        result == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
        result == CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE ||
        result == CUDA_ERROR_UNSUPPORTED_PTX_VERSION ||
        result == CUDA_ERROR_NO_BINARY_FOR_GPU)
        throw Skip(message);
    throw std::runtime_error(message);
}

void checkNvvm(nvvmResult result, const char* operation) {
    if (result != NVVM_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + nvvmGetErrorString(result));
}

std::vector<char> compileIr(int major, int minor) {
    nvvmProgram program = nullptr;
    checkNvvm(nvvmCreateProgram(&program), "nvvmCreateProgram");
    try {
        std::vector<char> ir(nvvm_ir, nvvm_ir + nvvm_ir_len);
        ir.push_back('\0');
        checkNvvm(nvvmAddModuleToProgram(program, ir.data(), ir.size(), "sample.ll"),
                  "nvvmAddModuleToProgram");
        std::string arch = "-arch=compute_" + std::to_string(major) + std::to_string(minor);
        const char* options[] = {arch.c_str()};
        nvvmResult result = nvvmCompileProgram(program, 1, options);
        if (result != NVVM_SUCCESS) {
            size_t size = 0;
            nvvmGetProgramLogSize(program, &size);
            std::vector<char> log(size ? size : 1, 0);
            if (size) nvvmGetProgramLog(program, log.data());
            throw std::runtime_error(std::string("nvvmCompileProgram: ") +
                                     nvvmGetErrorString(result) + "\n" + log.data());
        }
        size_t size = 0;
        checkNvvm(nvvmGetCompiledResultSize(program, &size), "nvvmGetCompiledResultSize");
        std::vector<char> ptx(size);
        checkNvvm(nvvmGetCompiledResult(program, ptx.data()), "nvvmGetCompiledResult");
        checkNvvm(nvvmDestroyProgram(&program), "nvvmDestroyProgram");
        return ptx;
    } catch (...) {
        if (program) nvvmDestroyProgram(&program);
        throw;
    }
}

struct Resources {
    CUcontext context = nullptr;
    CUmodule module = nullptr;
    CUlinkState link = nullptr;
    CUdeviceptr buffer = 0;
    ~Resources() {
        if (buffer) cuMemFree(buffer);
        if (module) cuModuleUnload(module);
        if (link) cuLinkDestroy(link);
        if (context) cuCtxDestroy(context);
    }
};

int run() {
    check(cuInit(0), "cuInit");
    int count = 0;
    check(cuDeviceGetCount(&count), "cuDeviceGetCount");
    if (!count) throw Skip("no CUDA device");
    CUdevice device;
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    int major = 0, minor = 0;
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "compute capability");
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "compute capability");
    if (major < 7 || (major == 7 && minor < 5)) throw Skip("requires compute capability 7.5 or later");
    char name[256] = {};
    check(cuDeviceGetName(name, sizeof(name), device), "cuDeviceGetName");
    std::printf("Device: %s, compute %d.%d\n", name, major, minor);

    Resources resources;
    check(cuCtxCreate(&resources.context, nullptr, 0, device), "cuCtxCreate");
    auto ptx = compileIr(major, minor);
    char errorLog[8192] = {};
    CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* values[] = {errorLog, reinterpret_cast<void*>(sizeof(errorLog))};
    check(cuLinkCreate(2, options, values, &resources.link), "cuLinkCreate");
    try {
        check(cuLinkAddData(resources.link, CU_JIT_INPUT_PTX, ptx.data(), ptx.size(),
                            "sample.ptx", 0, nullptr, nullptr), "cuLinkAddData");
        check(cuLinkAddFile(resources.link, CU_JIT_INPUT_LIBRARY, CUDA_DEVICE_RUNTIME,
                            0, nullptr, nullptr), "cuLinkAddFile libcudadevrt");
        void* cubin = nullptr;
        size_t cubinSize = 0;
        check(cuLinkComplete(resources.link, &cubin, &cubinSize), "cuLinkComplete");
        check(cuModuleLoadData(&resources.module, cubin), "cuModuleLoadData");
    } catch (...) {
        if (errorLog[0]) std::fprintf(stderr, "Driver JIT log: %s\n", errorLog);
        throw;
    }
    CUfunction kernel;
    check(cuModuleGetFunction(&kernel, resources.module, "kernel"), "cuModuleGetFunction");
    int results[5] = {};
    check(cuMemAlloc(&resources.buffer, sizeof(results)), "cuMemAlloc");
    check(cuMemcpyHtoD(resources.buffer, results, sizeof(results)), "cuMemcpyHtoD");
    int depth = 0;
    void* params[] = {&resources.buffer, &depth};
    check(cuLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, nullptr, params, nullptr), "cuLaunchKernel");
    check(cuCtxSynchronize(), "cuCtxSynchronize");
    check(cuMemcpyDtoH(results, resources.buffer, sizeof(results)), "cuMemcpyDtoH");
    std::printf("Depths 0..3: %d %d %d %d; launch status: %d\n",
                results[0], results[1], results[2], results[3], results[4]);
    if (results[0] != 1 || results[1] != 1 || results[2] != 1 ||
        results[3] != 1 || results[4] != 0)
        throw std::runtime_error("device-side launch result mismatch");
    std::puts("PASS: device-side-launch");
    return 0;
}
}

int runSample() {
    try { return run(); }
    catch (const Skip& e) { std::printf("SKIP: %s\n", e.what()); return 77; }
    catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}

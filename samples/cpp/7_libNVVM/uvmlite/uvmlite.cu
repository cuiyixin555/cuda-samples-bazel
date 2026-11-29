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

#include "uvmlite.h"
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
    ~Resources() {
        if (module) cuModuleUnload(module);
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
    int managed = 0, unified = 0;
    check(cuDeviceGetAttribute(&managed, CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, device), "managed memory");
    check(cuDeviceGetAttribute(&unified, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, device), "unified addressing");
    if (!managed || !unified) throw Skip("managed memory and unified addressing are required");
    char name[256] = {};
    check(cuDeviceGetName(name, sizeof(name), device), "cuDeviceGetName");
    std::printf("Device: %s, compute %d.%d\n", name, major, minor);

    Resources resources;
    check(cuCtxCreate(&resources.context, nullptr, 0, device), "cuCtxCreate");
    auto ptx = compileIr(major, minor);
    check(cuModuleLoadData(&resources.module, ptx.data()), "cuModuleLoadData");
    CUfunction kernel;
    check(cuModuleGetFunction(&kernel, resources.module, "test_kernel"), "cuModuleGetFunction");
    CUdeviceptr xxx, yyy;
    size_t xxxSize = 0, yyySize = 0;
    check(cuModuleGetGlobal(&xxx, &xxxSize, resources.module, "xxx"), "cuModuleGetGlobal xxx");
    check(cuModuleGetGlobal(&yyy, &yyySize, resources.module, "yyy"), "cuModuleGetGlobal yyy");
    if (xxxSize != sizeof(int) || yyySize != sizeof(int))
        throw std::runtime_error("managed global size mismatch");
    unsigned int xxxManaged = 0, yyyManaged = 0;
    check(cuPointerGetAttribute(&xxxManaged, CU_POINTER_ATTRIBUTE_IS_MANAGED, xxx), "managed xxx");
    check(cuPointerGetAttribute(&yyyManaged, CU_POINTER_ATTRIBUTE_IS_MANAGED, yyy), "managed yyy");
    if (!xxxManaged || !yyyManaged) throw std::runtime_error("globals are not managed");
    void *xxxHost = nullptr, *yyyHost = nullptr;
    check(cuPointerGetAttribute(&xxxHost, CU_POINTER_ATTRIBUTE_HOST_POINTER, xxx), "host pointer xxx");
    check(cuPointerGetAttribute(&yyyHost, CU_POINTER_ATTRIBUTE_HOST_POINTER, yyy), "host pointer yyy");
    if (!xxxHost || !yyyHost) throw std::runtime_error("null managed host pointer");
    int* x = static_cast<int*>(xxxHost);
    int* y = static_cast<int*>(yyyHost);
    std::printf("Initial values: xxx=%d, yyy=%d\n", *x, *y);
    if (*x != 10 || *y != 100) throw std::runtime_error("initial value mismatch");
    *x += 1;
    *y += 11;
    void* params[] = {&xxx};
    check(cuLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, nullptr, params, nullptr), "cuLaunchKernel");
    check(cuCtxSynchronize(), "cuCtxSynchronize");
    std::printf("Final values: xxx=%d, yyy=%d\n", *x, *y);
    if (*x != 31 || *y != 141) throw std::runtime_error("final value mismatch");
    std::puts("PASS: uvmlite");
    return 0;
}
}

int runSample() {
    try { return run(); }
    catch (const Skip& e) { std::printf("SKIP: %s\n", e.what()); return 77; }
    catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}

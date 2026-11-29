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

#include "cuda_shared_memory.h"

#include <cuda.h>
#include <nvvm.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
void checkCuda(CUresult result, const char* action) {
  if (result != CUDA_SUCCESS) {
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    std::fprintf(stderr, "%s failed: %s (%d)\n", action,
                 name == nullptr ? "unknown CUDA error" : name, result);
    std::exit(EXIT_FAILURE);
  }
}

void checkNvvm(nvvmResult result, const char* action, nvvmProgram program) {
  if (result == NVVM_SUCCESS) return;
  std::fprintf(stderr, "%s failed (NVVM error %d)\n", action, result);
  if (program != nullptr) {
    std::size_t size = 0;
    if (nvvmGetProgramLogSize(program, &size) == NVVM_SUCCESS && size > 1) {
      std::vector<char> log(size);
      if (nvvmGetProgramLog(program, log.data()) == NVVM_SUCCESS)
        std::fprintf(stderr, "%s\n", log.data());
    }
  }
  std::exit(EXIT_FAILURE);
}

std::string readFile(const char* path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    std::fprintf(stderr, "Cannot open NVVM IR file: %s\n", path);
    std::exit(EXIT_FAILURE);
  }
  return std::string(std::istreambuf_iterator<char>(input),
                     std::istreambuf_iterator<char>());
}

std::string compileIr(const char* path, int major, int minor) {
  const std::string ir = readFile(path);
  nvvmProgram program = nullptr;
  checkNvvm(nvvmCreateProgram(&program), "nvvmCreateProgram", nullptr);
  checkNvvm(nvvmAddModuleToProgram(program, ir.data(), ir.size(), path),
            "nvvmAddModuleToProgram", program);
  char architecture[32];
  std::snprintf(architecture, sizeof(architecture), "-arch=compute_%d%d",
                major, minor);
  const char* options[] = {architecture, "-opt=0"};
  checkNvvm(nvvmCompileProgram(program, 2, options), "nvvmCompileProgram",
            program);
  std::size_t size = 0;
  checkNvvm(nvvmGetCompiledResultSize(program, &size),
            "nvvmGetCompiledResultSize", program);
  std::string ptx(size, '\0');
  checkNvvm(nvvmGetCompiledResult(program, ptx.data()),
            "nvvmGetCompiledResult", program);
  checkNvvm(nvvmDestroyProgram(&program), "nvvmDestroyProgram", nullptr);
  return ptx;
}

void runKernel(CUmodule module, const char* input, unsigned int shared_bytes) {
  CUfunction kernel = nullptr;
  checkCuda(cuModuleGetFunction(&kernel, module, "foo"), "cuModuleGetFunction");
  checkCuda(cuLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, shared_bytes, nullptr,
                           nullptr, nullptr),
            "cuLaunchKernel");
  checkCuda(cuCtxSynchronize(), "cuCtxSynchronize");
  std::printf("PASS: generated and launched %s (`foo`, %u dynamic shared bytes)\n",
              input, shared_bytes);
}
}  // namespace

int runSample(int argc, char** argv) {
  const char* static_ir =
      argc > 1 ? argv[1]
               : "samples/cpp/7_libNVVM/cuda-shared-memory/shared_memory.ll";
  const char* dynamic_ir =
      argc > 2 ? argv[2] : "samples/cpp/7_libNVVM/cuda-shared-memory/extern_shared_memory.ll";

  checkCuda(cuInit(0), "cuInit");
  CUdevice device = 0;
  checkCuda(cuDeviceGet(&device, 0), "cuDeviceGet");
  int major = 0;
  int minor = 0;
  checkCuda(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                 device),
            "get compute capability");
  checkCuda(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                 device),
            "get compute capability");
  CUcontext context = nullptr;
  checkCuda(cuCtxCreate(&context, nullptr, 0, device), "cuCtxCreate");

  const std::string static_ptx = compileIr(static_ir, major, minor);
  if (static_ptx.find(".shared") == std::string::npos) {
    std::fprintf(stderr, "NVVM output for %s has no shared-memory section\n",
                 static_ir);
    return EXIT_FAILURE;
  }
  CUmodule static_module = nullptr;
  checkCuda(cuModuleLoadData(&static_module, static_ptx.c_str()),
            "cuModuleLoadData(static shared memory)");
  runKernel(static_module, static_ir, 0);
  checkCuda(cuModuleUnload(static_module), "cuModuleUnload");

  const std::string dynamic_ptx = compileIr(dynamic_ir, major, minor);
  if (dynamic_ptx.find(".shared") == std::string::npos) {
    std::fprintf(stderr, "NVVM output for %s has no shared-memory section\n",
                 dynamic_ir);
    return EXIT_FAILURE;
  }
  CUmodule dynamic_module = nullptr;
  checkCuda(cuModuleLoadData(&dynamic_module, dynamic_ptx.c_str()),
            "cuModuleLoadData(external shared memory)");
  runKernel(dynamic_module, dynamic_ir, 44);
  checkCuda(cuModuleUnload(dynamic_module), "cuModuleUnload");
  checkCuda(cuCtxDestroy(context), "cuCtxDestroy");
  return EXIT_SUCCESS;
}

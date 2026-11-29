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

#include "simple.h"

#include <cuda.h>
#include <nvvm.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
void checkCuda(CUresult result, const char* operation) {
  if (result != CUDA_SUCCESS) {
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
                 name == nullptr ? "unknown CUDA error" : name, result);
    std::exit(EXIT_FAILURE);
  }
}

void checkNvvm(nvvmResult result, const char* operation, nvvmProgram program) {
  if (result == NVVM_SUCCESS) return;
  std::size_t size = 0;
  if (program != nullptr && nvvmGetProgramLogSize(program, &size) == NVVM_SUCCESS &&
      size > 1) {
    std::vector<char> log(size);
    if (nvvmGetProgramLog(program, log.data()) == NVVM_SUCCESS)
      std::fprintf(stderr, "%s: %s\n", operation, log.data());
  } else {
    std::fprintf(stderr, "%s failed (NVVM error %d)\n", operation, result);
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

std::string compileIr(const std::string& ir, const char* path,
                      int major, int minor) {
  nvvmProgram program = nullptr;
  checkNvvm(nvvmCreateProgram(&program), "nvvmCreateProgram", nullptr);
  checkNvvm(nvvmAddModuleToProgram(program, ir.data(), ir.size(), path),
            "nvvmAddModuleToProgram", program);
  char architecture[32];
  std::snprintf(architecture, sizeof(architecture), "-arch=compute_%d%d",
                major, minor);
  const char* options[] = {architecture};
  checkNvvm(nvvmCompileProgram(program, 1, options), "nvvmCompileProgram",
            program);

  std::size_t ptx_size = 0;
  checkNvvm(nvvmGetCompiledResultSize(program, &ptx_size),
            "nvvmGetCompiledResultSize", program);
  std::string ptx(ptx_size, '\0');
  checkNvvm(nvvmGetCompiledResult(program, ptx.data()),
            "nvvmGetCompiledResult", program);
  checkNvvm(nvvmDestroyProgram(&program), "nvvmDestroyProgram", nullptr);
  return ptx;
}
}  // namespace

int runSample(int argc, char** argv) {
  const char* ir_path = argc > 1 ? argv[1]
                                 : "samples/cpp/7_libNVVM/simple/simple-gpu64.ll";
  std::string ir = readFile(ir_path);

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
  char device_name[128] = {};
  checkCuda(cuDeviceGetName(device_name, sizeof(device_name), device),
            "cuDeviceGetName");

  const std::string ptx = compileIr(ir, ir_path, major, minor);
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUfunction kernel = nullptr;
  checkCuda(cuCtxCreate(&context, nullptr, 0, device), "cuCtxCreate");
  checkCuda(cuModuleLoadData(&module, ptx.c_str()), "cuModuleLoadData");
  checkCuda(cuModuleGetFunction(&kernel, module, "simple"),
            "cuModuleGetFunction");

  constexpr unsigned int kCount = 32;
  CUdeviceptr device_data = 0;
  checkCuda(cuMemAlloc(&device_data, kCount * sizeof(int)), "cuMemAlloc");
  void* parameters[] = {&device_data};
  checkCuda(cuLaunchKernel(kernel, 1, 1, 1, kCount, 1, 1, 0, nullptr,
                           parameters, nullptr),
            "cuLaunchKernel");
  std::vector<int> result(kCount);
  checkCuda(cuMemcpyDtoH(result.data(), device_data, kCount * sizeof(int)),
            "cuMemcpyDtoH");
  checkCuda(cuMemFree(device_data), "cuMemFree");
  checkCuda(cuModuleUnload(module), "cuModuleUnload");
  checkCuda(cuCtxDestroy(context), "cuCtxDestroy");

  for (unsigned int i = 0; i < kCount; ++i) {
    if (result[i] != static_cast<int>(i)) {
      std::fprintf(stderr, "result[%u] = %d, expected %u\n", i, result[i], i);
      return EXIT_FAILURE;
    }
  }
  std::printf("PASS: libNVVM compiled simple-gpu64.ll to PTX and ran on %s "
              "(compute_%d%d); all %u values match.\n",
              device_name, major, minor, kCount);
  return EXIT_SUCCESS;
}

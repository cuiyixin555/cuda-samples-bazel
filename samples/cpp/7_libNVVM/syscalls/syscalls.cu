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

#include "syscalls.h"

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
  if (result == CUDA_SUCCESS) return;
  const char* name = nullptr;
  cuGetErrorName(result, &name);
  std::fprintf(stderr, "%s failed: %s (%d)\n", action,
               name == nullptr ? "unknown CUDA error" : name, result);
  std::exit(EXIT_FAILURE);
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

  const char* cuda_home = std::getenv("CUDA_HOME");
  if (cuda_home == nullptr || *cuda_home == '\0') cuda_home = "/usr/local/cuda";
  const std::string libdevice_path = std::string(cuda_home) +
                                     "/nvvm/libdevice/libdevice.10.bc";
  const std::string libdevice = readFile(libdevice_path.c_str());
  checkNvvm(nvvmLazyAddModuleToProgram(program, libdevice.data(),
                                       libdevice.size(), libdevice_path.c_str()),
            "nvvmLazyAddModuleToProgram", program);
  char architecture[32];
  std::snprintf(architecture, sizeof(architecture), "-arch=compute_%d%d",
                major, minor);
  const char* options[] = {architecture};
  checkNvvm(nvvmCompileProgram(program, 1, options), "nvvmCompileProgram",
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

CUmodule loadModule(const std::string& ptx) {
  CUmodule module = nullptr;
  checkCuda(cuModuleLoadData(&module, ptx.c_str()), "cuModuleLoadData");
  return module;
}

void launch(CUmodule module, const char* label, void** parameters) {
  CUfunction kernel = nullptr;
  checkCuda(cuModuleGetFunction(&kernel, module, "foo"),
            "cuModuleGetFunction");
  checkCuda(cuLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, nullptr, parameters,
                           nullptr),
            "cuLaunchKernel");
  checkCuda(cuCtxSynchronize(), "cuCtxSynchronize");
  std::printf("PASS: launched NVVM syscall kernel %s\n", label);
}
}  // namespace

int runSample(int argc, char** argv) {
  const char* malloc_ir =
      argc > 1 ? argv[1] : "samples/cpp/7_libNVVM/syscalls/malloc-free.ll";
  const char* printf_ir =
      argc > 2 ? argv[2] : "samples/cpp/7_libNVVM/syscalls/vprintf.ll";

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

  CUmodule malloc_module = loadModule(compileIr(malloc_ir, major, minor));
  launch(malloc_module, "malloc/free", nullptr);
  checkCuda(cuModuleUnload(malloc_module), "cuModuleUnload");

  CUmodule printf_module = loadModule(compileIr(printf_ir, major, minor));
  const char device_text[] = "device";
  CUdeviceptr device_text_ptr = 0;
  checkCuda(cuMemAlloc(&device_text_ptr, sizeof(device_text)),
            "cuMemAlloc(string)");
  checkCuda(cuMemcpyHtoD(device_text_ptr, device_text, sizeof(device_text)),
            "cuMemcpyHtoD(string)");
  char character = 'X';
  short short_value = 7;
  int integer_value = 42;
  long long_value = 123456;
  float float_value = 1.5f;
  double double_value = 2.25;
  void* printf_parameters[] = {&character, &short_value, &integer_value,
                               &long_value, &float_value, &double_value,
                               &device_text_ptr};
  launch(printf_module, "vprintf", printf_parameters);
  checkCuda(cuMemFree(device_text_ptr), "cuMemFree(string)");
  checkCuda(cuModuleUnload(printf_module), "cuModuleUnload");
  checkCuda(cuCtxDestroy(context), "cuCtxDestroy");
  return EXIT_SUCCESS;
}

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

#include "ptxgen.h"

#include <nvvm.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
std::string readFile(const char* path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    std::fprintf(stderr, "ptxgen: cannot open %s\n", path);
    std::exit(EXIT_FAILURE);
  }
  return std::string(std::istreambuf_iterator<char>(input),
                     std::istreambuf_iterator<char>());
}

void reportLog(nvvmProgram program) {
  std::size_t size = 0;
  if (nvvmGetProgramLogSize(program, &size) != NVVM_SUCCESS || size <= 1)
    return;
  std::vector<char> log(size);
  if (nvvmGetProgramLog(program, log.data()) == NVVM_SUCCESS &&
      log.front() != '\0')
    std::fprintf(stderr, "%s", log.data());
}

[[noreturn]] void fail(const char* action, nvvmResult result,
                       nvvmProgram program) {
  std::fprintf(stderr, "ptxgen: %s failed (NVVM error %d)\n", action, result);
  if (program != nullptr) reportLog(program);
  std::exit(EXIT_FAILURE);
}
}  // namespace

int runSample(int argc, char** argv) {
  if (argc == 1) {
    std::fprintf(stderr,
                 "Usage: ptxgen_demo [NVVM-option]... FILE...\n"
                 "Example: ptxgen_demo -arch=compute_75 "
                 "samples/cpp/7_libNVVM/ptxgen/test.ll\n");
    return EXIT_FAILURE;
  }

  std::vector<const char*> options;
  std::vector<const char*> filenames;
  bool has_arch = false;
  for (int i = 1; i < argc; ++i) {
    if (argv[i][0] == '-') {
      options.push_back(argv[i]);
      has_arch |= std::strncmp(argv[i], "-arch=", 6) == 0;
    } else {
      filenames.push_back(argv[i]);
    }
  }
  if (filenames.empty()) {
    std::fprintf(stderr, "ptxgen: at least one IR file is required\n");
    return EXIT_FAILURE;
  }
  if (!has_arch) options.push_back("-arch=compute_75");

  nvvmProgram program = nullptr;
  nvvmResult result = nvvmCreateProgram(&program);
  if (result != NVVM_SUCCESS) fail("nvvmCreateProgram", result, nullptr);
  for (const char* filename : filenames) {
    const std::string ir = readFile(filename);
    result = nvvmAddModuleToProgram(program, ir.data(), ir.size(), filename);
    if (result != NVVM_SUCCESS) fail("nvvmAddModuleToProgram", result, program);
  }

  result = nvvmVerifyProgram(program, options.size(), options.data());
  if (result != NVVM_SUCCESS) fail("nvvmVerifyProgram", result, program);

  const char* cuda_home = std::getenv("CUDA_HOME");
  if (cuda_home == nullptr || *cuda_home == '\0') cuda_home = "/usr/local/cuda";
  const std::string libdevice = std::string(cuda_home) +
                                "/nvvm/libdevice/libdevice.10.bc";
  const std::string bitcode = readFile(libdevice.c_str());
  result = nvvmLazyAddModuleToProgram(program, bitcode.data(), bitcode.size(),
                                      libdevice.c_str());
  if (result != NVVM_SUCCESS)
    fail("nvvmLazyAddModuleToProgram(libdevice)", result, program);

  result = nvvmCompileProgram(program, options.size(), options.data());
  if (result != NVVM_SUCCESS) fail("nvvmCompileProgram", result, program);
  reportLog(program);

  std::size_t ptx_size = 0;
  result = nvvmGetCompiledResultSize(program, &ptx_size);
  if (result != NVVM_SUCCESS)
    fail("nvvmGetCompiledResultSize", result, program);
  std::vector<char> ptx(ptx_size);
  result = nvvmGetCompiledResult(program, ptx.data());
  if (result != NVVM_SUCCESS)
    fail("nvvmGetCompiledResult", result, program);
  std::fputs(ptx.data(), stdout);
  result = nvvmDestroyProgram(&program);
  if (result != NVVM_SUCCESS) fail("nvvmDestroyProgram", result, nullptr);
  return EXIT_SUCCESS;
}

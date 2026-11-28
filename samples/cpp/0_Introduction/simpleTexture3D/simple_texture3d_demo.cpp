// MIT License
//
// Copyright (c) 2025 CUI Xin (崔 欣)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "simple_texture3d.h"
#include <cstdlib>
#include <cstring>
#include <iostream>
int main(int argc, char** argv) {
  const char* path = "samples/cpp/0_Introduction/simpleTexture3D/data/Bucky.raw";
  bool kernel_test = false, self_test = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--kernel-test") == 0) kernel_test = true;
    else if (std::strcmp(argv[i], "--self-test") == 0) self_test = true;
    else if (std::strcmp(argv[i], "--volume") == 0 && i + 1 < argc) path = argv[++i];
    else {
      std::cerr << "Usage: " << argv[0] << " [--volume file] [--kernel-test|--self-test]\n";
      return EXIT_FAILURE;
    }
  }
  if (kernel_test && self_test) {
    std::cerr << "Choose only one test mode\n"; return EXIT_FAILURE;
  }
  return simple_texture3d::run_demo(path, kernel_test, self_test);
}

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
#include "simple_texture_drv.h"
#include <cstdlib>
#include <iostream>
int main(int argc, char** argv) {
  if (argc != 3 && argc != 5) {
    std::cerr << "Usage: " << argv[0] << " <module.ptx> <output.pgm> [input.pgm reference.pgm]\n";
    return EXIT_FAILURE;
  }
  const char* input = argc == 5 ? argv[3] : "samples/cpp/0_Introduction/simpleTexture/data/teapot512.pgm";
  const char* reference = argc == 5 ? argv[4] : "samples/cpp/0_Introduction/simpleTexture/data/ref_rotated.pgm";
  const bool ok = simple_texture_drv::run_demo(argv[1], input, reference, argv[2]);
  std::cout << (ok ? "Test PASSED" : "Test FAILED") << '\n';
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

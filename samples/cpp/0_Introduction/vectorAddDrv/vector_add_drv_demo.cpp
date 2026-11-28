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

#include "vector_add_drv.h"

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <iostream>

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    std::cerr << "Usage: " << argv[0] << " <module.ptx> [element_count]\n";
    return EXIT_FAILURE;
  }
  int count = 50000;
  if (argc == 3) {
    const char* text = argv[2];
    if (*text == '\0') {
      std::cerr << "element_count must be a positive integer\n";
      return EXIT_FAILURE;
    }
    for (const char* p = text; *p != '\0'; ++p) {
      if (*p < '0' || *p > '9') {
        std::cerr << "element_count must be a positive integer\n";
        return EXIT_FAILURE;
      }
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(text, &end, 10);
    if (errno != 0 || *end != '\0' || parsed == 0 || parsed > INT_MAX) {
      std::cerr << "element_count must be a positive integer within int range\n";
      return EXIT_FAILURE;
    }
    count = static_cast<int>(parsed);
  }
  const bool passed = vector_add_drv::run_demo(argv[1], count);
  std::cout << (passed ? "Test PASSED" : "Test FAILED") << '\n';
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

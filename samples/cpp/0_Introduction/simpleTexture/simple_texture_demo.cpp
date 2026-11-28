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

#include "simple_texture.h"

#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  const char* input = "samples/cpp/0_Introduction/simpleTexture/data/teapot512.pgm";
  const char* reference = "samples/cpp/0_Introduction/simpleTexture/data/ref_rotated.pgm";
  const char* output = "simple_texture_out.pgm";
  bool custom_input = false;
  bool custom_reference = false;
  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];
    if ((option != "--input" && option != "--reference" && option != "--output") ||
        i + 1 == argc || *argv[i + 1] == '\0') {
      std::cerr << "Usage: " << argv[0]
                << " [--input file --reference file] [--output file]\n";
      return EXIT_FAILURE;
    }
    if (option == "--input") {
      input = argv[++i];
      custom_input = true;
    } else if (option == "--reference") {
      reference = argv[++i];
      custom_reference = true;
    } else {
      output = argv[++i];
    }
  }
  if (custom_input != custom_reference) {
    std::cerr << "--input and --reference must be supplied together\n";
    return EXIT_FAILURE;
  }
  const bool passed = simple_texture::run_demo(input, reference, output);
  std::cout << (passed ? "Test PASSED" : "Test FAILED") << '\n';
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

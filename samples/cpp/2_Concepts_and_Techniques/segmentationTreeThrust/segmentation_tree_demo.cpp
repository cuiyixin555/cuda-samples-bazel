// MIT License
//
// Copyright (c) 2025 CUI Xin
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
#include "segmentation_tree.h"
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  const char* image = "samples/cpp/2_Concepts_and_Techniques/segmentationTreeThrust/data/test.ppm";
  const char* reference_00 =
      "samples/cpp/2_Concepts_and_Techniques/segmentationTreeThrust/data/ref_00.ppm";
  const char* reference_09 =
      "samples/cpp/2_Concepts_and_Techniques/segmentationTreeThrust/data/ref_09.ppm";
  std::string output = "segmentationTreeThrust_output";
  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];
    if ((option != "--image" && option != "--output-dir") || i + 1 >= argc ||
        argv[i + 1][0] == '\0') {
      std::cerr << "Usage: " << argv[0] << " [--image file.ppm] [--output-dir directory]\n";
      return EXIT_FAILURE;
    }
    if (option == "--image") image = argv[++i];
    else output = argv[++i];
  }
  try {
    std::filesystem::create_directories(output);
  } catch (const std::filesystem::filesystem_error& error) {
    std::cerr << "Cannot create output directory: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  const bool passed = segmentation_tree::run_demo(image, reference_00, reference_09, output.c_str());
  std::cout << (passed ? "Test PASSED\n" : "Test FAILED\n");
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

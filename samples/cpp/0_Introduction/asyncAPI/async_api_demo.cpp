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

#include "async_api.h"

#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

constexpr std::size_t kDefaultElementCount = 16 * 1024 * 1024;

bool parse_element_count(const char* text, std::size_t* value) {
  if (text == nullptr || *text == '\0') {
    return false;
  }

  char* end = nullptr;
  errno = 0;
  const unsigned long long parsed = std::strtoull(text, &end, 10);
  if (errno != 0 || *end != '\0' ||
      parsed > std::numeric_limits<std::size_t>::max()) {
    return false;
  }

  *value = static_cast<std::size_t>(parsed);
  return *value != 0;
}

}  // namespace

int main(int argc, char* argv[]) {
  std::size_t element_count = kDefaultElementCount;
  if (argc > 2) {
    std::cerr << "Usage: " << argv[0] << " [element_count]\n";
    return EXIT_FAILURE;
  }
  if (argc == 2 && !parse_element_count(argv[1], &element_count)) {
    std::cerr << "element_count must be a positive integer\n";
    return EXIT_FAILURE;
  }

  const bool passed = async_api::run_demo(element_count);
  std::cout << (passed ? "Test PASSED" : "Test FAILED") << '\n';
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

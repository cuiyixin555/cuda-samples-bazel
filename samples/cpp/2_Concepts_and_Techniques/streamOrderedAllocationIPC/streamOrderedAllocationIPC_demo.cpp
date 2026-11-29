// MIT License
//
// Copyright (c) 2026 CUI Xin (崔 欣)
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

#include "streamOrderedAllocationIPC.h"
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--ipc-child") == 0) {
    char* end = nullptr;
    errno = 0;
    const long fd = std::strtol(argv[2], &end, 10);
    if (errno != 0 || !end || *end != '\0' || fd < 0 ||
        fd > std::numeric_limits<int>::max()) {
      std::cerr << "Invalid IPC socket descriptor\n";
      return EXIT_FAILURE;
    }
    return streamOrderedAllocationIPC::run_child(static_cast<int>(fd));
  }
  if (argc != 1) {
    std::cerr << "Usage: " << argv[0] << '\n';
    return EXIT_FAILURE;
  }
  return streamOrderedAllocationIPC::run_demo();
}

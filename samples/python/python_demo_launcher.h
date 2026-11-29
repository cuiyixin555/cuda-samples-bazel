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

#ifndef SAMPLES_PYTHON_PYTHON_DEMO_LAUNCHER_H_
#define SAMPLES_PYTHON_PYTHON_DEMO_LAUNCHER_H_

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

inline int launch_python_demo(const char* script_relative_path, int argc,
                              char** argv) {
  const char* workspace = std::getenv("BUILD_WORKSPACE_DIRECTORY");
  if (workspace == nullptr || *workspace == '\0') {
    std::cerr << "Run this launcher with `bazel run` so the Python sample path "
                 "can be resolved.\n";
    return EXIT_FAILURE;
  }

  const std::filesystem::path script =
      std::filesystem::path(workspace) / script_relative_path;
  std::error_code error;
  if (!std::filesystem::is_regular_file(script, error) || error) {
    std::cerr << "Python sample script not found: " << script << '\n';
    return EXIT_FAILURE;
  }

  std::filesystem::current_path(script.parent_path(), error);
  if (error) {
    std::cerr << "Unable to set sample working directory: " << error.message()
              << '\n';
    return EXIT_FAILURE;
  }

  const char* python = std::getenv("PYTHON");
  if (python == nullptr || *python == '\0') {
    python = "python3";
  }

  std::vector<std::string> arguments;
  arguments.reserve(static_cast<std::size_t>(argc) + 1);
  arguments.emplace_back(python);
  arguments.push_back(script.string());
  for (int index = 1; index < argc; ++index) {
    arguments.emplace_back(argv[index]);
  }

  std::vector<char*> python_argv;
  python_argv.reserve(arguments.size() + 1);
  for (std::string& argument : arguments) {
    python_argv.push_back(argument.data());
  }
  python_argv.push_back(nullptr);

#if defined(_WIN32)
  _execvp(python, python_argv.data());
#else
  execvp(python, python_argv.data());
#endif

  std::cerr << "Unable to launch Python interpreter '" << python
            << "': " << std::strerror(errno) << '\n';
  return 127;
}

#endif  // SAMPLES_PYTHON_PYTHON_DEMO_LAUNCHER_H_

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

#include "cuda_nv_sci_nv_media.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char *argv[]) {
    namespace fs = std::filesystem;
    std::vector<std::string> arguments;
    bool has_config = false;
    for (int i = 0; i < argc; ++i) {
        arguments.emplace_back(argv[i]);
        if (i == 0) continue;
        const std::string &arg = arguments.back();
        if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: " << argv[0]
                      << " [-cf=sample.cfg] [-device=0] [-iterations=100]\n"
                         "Relative inputfile paths are resolved beside the config file.\n";
            return EXIT_SUCCESS;
        }
        const std::string option = arg.rfind("--", 0) == 0 ? arg.substr(1) : arg;
        if (option.rfind("-cf=", 0) == 0 && option.size() > 4) {
            has_config = true;
        } else if (!((option.rfind("-device=", 0) == 0 && option.size() > 8) ||
                     (option.rfind("-iterations=", 0) == 0 && option.size() > 12))) {
            std::cerr << "Invalid option: " << arg << "; use -cf=, -device= or -iterations=.\n";
            return EXIT_FAILURE;
        }
    }
    try {
        if (!has_config) {
            fs::path config = "sample.cfg";
            if (!fs::is_regular_file(config)) {
                config = fs::path(argv[0]).parent_path() / "sample.cfg";
                if (!fs::is_regular_file(config)) {
                    if (const char *root = std::getenv("BUILD_WORKSPACE_DIRECTORY")) {
                        config = fs::path(root) / "samples/cpp/8_Platform_Specific/Tegra/"
                                                 "cudaNvSciNvMedia/sample.cfg";
                    }
                }
            }
            if (!fs::is_regular_file(config)) {
                std::cerr << "sample.cfg not found; pass -cf=/path/to/sample.cfg.\n";
                return EXIT_FAILURE;
            }
            arguments.push_back("-cf=" + fs::absolute(config).string());
        }
        std::vector<char *> forwarded;
        for (std::string &arg : arguments) forwarded.push_back(arg.data());
        forwarded.push_back(nullptr);
        return cuda_nv_sci_nv_media::run_demo(static_cast<int>(arguments.size()), forwarded.data());
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}

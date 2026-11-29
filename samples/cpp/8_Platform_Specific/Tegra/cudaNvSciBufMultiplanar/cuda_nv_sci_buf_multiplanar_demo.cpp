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

#include "cuda_nv_sci_buf_multiplanar.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>

int main(int argc, char *argv[]) {
    namespace fs = std::filesystem;
    if (argc > 3 || (argc == 2 && (std::string(argv[1]) == "--help" ||
                                  std::string(argv[1]) == "-h"))) {
        std::cout << "Usage: " << argv[0] << " [input.yuv [output.yuv]]\n";
        return argc > 3 ? EXIT_FAILURE : EXIT_SUCCESS;
    }
    try {
        fs::path input = argc > 1 ? fs::path(argv[1]) : fs::path("yuv_planar_img1.yuv");
        if (argc == 1 && !fs::is_regular_file(input)) {
            input = fs::path(argv[0]).parent_path() / "yuv_planar_img1.yuv";
            if (!fs::is_regular_file(input)) {
                if (const char *root = std::getenv("BUILD_WORKSPACE_DIRECTORY")) {
                    input = fs::path(root) / "samples/cpp/8_Platform_Specific/Tegra/"
                                            "cudaNvSciBufMultiplanar/yuv_planar_img1.yuv";
                }
            }
        }
        fs::path output = argc > 2 ? argv[2] : "image_out.yuv";
        if (!fs::is_regular_file(input) || fs::file_size(input) != 720 * 480 * 3 / 2) {
            std::cerr << "Input must be one 720x480 8-bit Y/V/U planar frame (518400 bytes).\n";
            return EXIT_FAILURE;
        }
        if (fs::weakly_canonical(input) == fs::weakly_canonical(output) ||
            (fs::exists(output) && fs::equivalent(input, output))) {
            std::cerr << "Output must not overwrite the input.\n";
            return EXIT_FAILURE;
        }
        return cuda_nv_sci_buf_multiplanar::run_demo(input.string(), output.string());
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}

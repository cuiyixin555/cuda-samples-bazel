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

#include "sgi_image.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
void put(std::vector<uint8_t> &file, size_t offset, uint32_t value, size_t size) {
    for (size_t i = 0; i < size; ++i) file[offset + size - 1 - i] = (value >> (i * 8)) & 255;
}
std::vector<uint8_t> header(bool rle) {
    std::vector<uint8_t> file(512, 0);
    put(file, 0, 474, 2);
    file[2] = rle;
    file[3] = 1;
    put(file, 4, 3, 2);
    put(file, 6, 2, 2);
    put(file, 8, 2, 2);
    put(file, 10, 3, 2);
    return file;
}
}

int main(int argc, char *argv[]) {
    try {
        std::vector<uint8_t> rgba;
        auto raw = header(false);
        raw.insert(raw.end(), {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120});
        require(sgi_image::decode_rgba(raw, 2, 2, rgba), "uncompressed RGB decode failed");
        require(rgba == std::vector<uint8_t>({30, 70, 110, 255, 40, 80, 120, 255,
                                             10, 50, 90, 255, 20, 60, 100, 255}),
                "planar channels, vertical orientation or alpha incorrect");
        auto rle = header(true);
        rle.resize(512 + 6 * 8);
        for (size_t row = 0; row < 6; ++row) {
            put(rle, 512 + row * 4, static_cast<uint32_t>(rle.size()), 4);
            put(rle, 512 + 6 * 4 + row * 4, row % 2 ? 4 : 3, 4);
            if (row % 2) {
                rle.insert(rle.end(), {130, static_cast<uint8_t>(row * 10),
                                       static_cast<uint8_t>(row * 10 + 1), 0});
            } else {
                rle.insert(rle.end(), {2, static_cast<uint8_t>(row * 10), 0});
            }
        }
        require(sgi_image::decode_rgba(rle, 2, 2, rgba), "RLE literal/repeat decode failed");
        require(rgba == std::vector<uint8_t>({10, 30, 50, 255, 11, 31, 51, 255,
                                             0, 20, 40, 255, 0, 20, 40, 255}),
                "RLE channel values incorrect");
        require(!sgi_image::decode_rgba(rle, 3, 2, rgba) && rgba.empty(), "dimension mismatch accepted");
        auto invalid = rle;
        invalid.pop_back();
        require(!sgi_image::decode_rgba(invalid, 2, 2, rgba), "truncated RLE accepted");
        invalid = rle;
        invalid[512 + 6 * 8] = 3;
        require(!sgi_image::decode_rgba(invalid, 2, 2, rgba), "oversized RLE packet accepted");
        invalid = rle;
        put(invalid, 512, 0, 4);
        require(!sgi_image::decode_rgba(invalid, 2, 2, rgba), "invalid row offset accepted");
        require(argc == 2, "expected upstream teapot asset path");
        std::ifstream input(argv[1], std::ios::binary);
        std::vector<uint8_t> teapot((std::istreambuf_iterator<char>(input)),
                                    std::istreambuf_iterator<char>());
        require(sgi_image::decode_rgba(teapot, 1024, 1024, rgba), "upstream SGI teapot decode failed");
        require(rgba.size() == 1024 * 1024 * 4, "decoded teapot size incorrect");
        std::cout << "SGI decoding tests passed (no NvMedia/CUDA operations tested).\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

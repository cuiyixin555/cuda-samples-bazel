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

#include <algorithm>
#include <cstddef>
#include <limits>

namespace sgi_image {
namespace {
uint32_t big_endian(const std::vector<uint8_t> &file, size_t offset, size_t bytes) {
    uint32_t value = 0;
    for (size_t i = 0; i < bytes; ++i) value = (value << 8) | file[offset + i];
    return value;
}
}

bool decode_rgba(const std::vector<uint8_t> &file, uint32_t width, uint32_t height,
                 std::vector<uint8_t> &rgba) {
    rgba.clear();
    if (file.size() < 512 || big_endian(file, 0, 2) != 474 ||
        file[2] > 1 || file[3] != 1 || big_endian(file, 4, 2) != 3 ||
        big_endian(file, 6, 2) != width || big_endian(file, 8, 2) != height ||
        width == 0 || height == 0 || big_endian(file, 104, 4) != 0) return false;
    const uint32_t channels = big_endian(file, 10, 2);
    if (channels != 3 && channels != 4) return false;
    if (static_cast<uint64_t>(width) * height > std::numeric_limits<size_t>::max() / 4)
        return false;
    const size_t rows = static_cast<size_t>(height) * channels;
    const size_t table_end = 512 + rows * 8;
    if (file[2] == 1 && file.size() < table_end) return false;
    if (file[2] == 0 && file.size() < 512 + rows * width) return false;
    std::vector<uint8_t> output(static_cast<size_t>(width) * height * 4, 255);
    std::vector<uint8_t> scanline(width);
    for (uint32_t channel = 0; channel < channels; ++channel) {
        for (uint32_t y = 0; y < height; ++y) {
            const size_t row = static_cast<size_t>(channel) * height + y;
            if (file[2] == 0) {
                std::copy_n(file.begin() + 512 + row * width, width, scanline.begin());
            } else {
                size_t offset = big_endian(file, 512 + row * 4, 4);
                const size_t length = big_endian(file, 512 + rows * 4 + row * 4, 4);
                if (offset < table_end || offset > file.size() || length > file.size() - offset)
                    return false;
                const size_t end = offset + length;
                size_t x = 0;
                bool terminated = false;
                while (offset < end) {
                    const uint8_t packet = file[offset++];
                    const size_t count = packet & 127;
                    if (count == 0) {
                        terminated = true;
                        break;
                    }
                    if (count > width - x) return false;
                    if (packet & 128) {
                        if (count > end - offset) return false;
                        std::copy_n(file.begin() + offset, count, scanline.begin() + x);
                        offset += count;
                    } else {
                        if (offset == end) return false;
                        std::fill_n(scanline.begin() + x, count, file[offset++]);
                    }
                    x += count;
                }
                if (!terminated || x != width) return false;
            }
            // SGI scanlines start at the bottom; NvMedia packed pixels start at the top.
            for (uint32_t x = 0; x < width; ++x) {
                output[(static_cast<size_t>(height - 1 - y) * width + x) * 4 + channel] = scanline[x];
            }
        }
    }
    rgba.swap(output);
    return true;
}
}

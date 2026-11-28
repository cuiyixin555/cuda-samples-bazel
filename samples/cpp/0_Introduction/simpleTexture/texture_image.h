/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#ifndef SAMPLES_CPP_0_INTRODUCTION_SIMPLETEXTURE_TEXTURE_IMAGE_H_
#define SAMPLES_CPP_0_INTRODUCTION_SIMPLETEXTURE_TEXTURE_IMAGE_H_
#include <cctype>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace texture_image {
constexpr float kAngle = 0.5f;
constexpr float kEpsilon = 0.005f;
struct Image {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> pixels;
};
inline bool read_token(std::istream& stream, std::string& token) {
  token.clear();
  while (true) {
    const int c = stream.peek();
    if (c == EOF) return false;
    if (std::isspace(static_cast<unsigned char>(c))) stream.get();
    else if (c == '#') stream.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    else break;
  }
  while (true) {
    const int c = stream.peek();
    if (c == EOF || std::isspace(static_cast<unsigned char>(c)) || c == '#') break;
    token.push_back(static_cast<char>(stream.get()));
    if (token.size() > 32) return false;
  }
  return !token.empty();
}
inline bool parse_positive_int(const std::string& token, int& value) {
  if (token.empty()) return false;
  int result = 0;
  for (const char c : token) {
    if (c < '0' || c > '9' ||
        result > (std::numeric_limits<int>::max() - (c - '0')) / 10) return false;
    result = result * 10 + (c - '0');
  }
  value = result;
  return value > 0;
}
inline bool load_pgm(const char* path, Image& image) {
  std::ifstream file(path, std::ios::binary);
  if (!file) { std::cerr << "Cannot open PGM: " << path << '\n'; return false; }
  std::string token;
  int max_value = 0;
  if (!read_token(file, token) || token != "P5" ||
      !read_token(file, token) || !parse_positive_int(token, image.width) ||
      !read_token(file, token) || !parse_positive_int(token, image.height) ||
      !read_token(file, token) || !parse_positive_int(token, max_value) || max_value != 255) {
    std::cerr << "Invalid or unsupported PGM header: " << path << '\n'; return false;
  }
  const int separator = file.get();
  if (separator == EOF || !std::isspace(static_cast<unsigned char>(separator))) {
    std::cerr << "Missing PGM pixel separator: " << path << '\n'; return false;
  }
  if (separator == '\r' && file.peek() == '\n') file.get();
  const std::size_t width = static_cast<std::size_t>(image.width);
  const std::size_t height = static_cast<std::size_t>(image.height);
  if (height > std::numeric_limits<std::size_t>::max() / width ||
      width * height > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
    std::cerr << "PGM dimensions are too large: " << path << '\n'; return false;
  }
  const std::size_t size = width * height;
  const std::streampos start = file.tellg();
  file.seekg(0, std::ios::end);
  const std::streampos end = file.tellg();
  if (start < 0 || end < start || static_cast<unsigned long long>(end - start) < size) {
    std::cerr << "Truncated PGM: " << path << '\n'; return false;
  }
  file.seekg(start);
  image.pixels.resize(size);
  if (!file.read(reinterpret_cast<char*>(image.pixels.data()), static_cast<std::streamsize>(size))) {
    std::cerr << "Failed to read PGM pixels: " << path << '\n'; return false;
  }
  return true;
}
inline bool save_pgm(const char* path, const Image& image) {
  std::ofstream file(path, std::ios::binary);
  if (!file) { std::cerr << "Cannot open output PGM: " << path << '\n'; return false; }
  file << "P5\n" << image.width << ' ' << image.height << "\n255\n";
  file.write(reinterpret_cast<const char*>(image.pixels.data()),
             static_cast<std::streamsize>(image.pixels.size()));
  file.close();
  if (!file) { std::cerr << "Failed to write output PGM: " << path << '\n'; return false; }
  return true;
}
inline bool check_output_path(const char* output, const char* input, const char* reference) {
  std::error_code error;
  const bool exists = std::filesystem::exists(output, error);
  if (error) { std::cerr << "Cannot inspect output path: " << error.message() << '\n'; return false; }
  if (!exists) return true;
  const bool is_input = std::filesystem::equivalent(output, input, error);
  if (error) { std::cerr << "Cannot compare output and input paths: " << error.message() << '\n'; return false; }
  const bool is_reference = std::filesystem::equivalent(output, reference, error);
  if (error) { std::cerr << "Cannot compare output and reference paths: " << error.message() << '\n'; return false; }
  if (is_input || is_reference) {
    std::cerr << "Output must not overwrite the input or reference image\n"; return false;
  }
  return true;
}
inline int wrap(int x, int size) {
  const int value = x % size;
  return value < 0 ? value + size : value;
}
inline float reference_pixel(const Image& image, int x, int y) {
  const float u = static_cast<float>(x) - static_cast<float>(image.width) / 2.0f;
  const float v = static_cast<float>(y) - static_cast<float>(image.height) / 2.0f;
  const float tu = (u * std::cos(kAngle) - v * std::sin(kAngle)) / image.width + 0.5f;
  const float tv = (v * std::cos(kAngle) + u * std::sin(kAngle)) / image.height + 0.5f;
  const float tx = tu * image.width - 0.5f, ty = tv * image.height - 0.5f;
  const int x0 = static_cast<int>(std::floor(tx)), y0 = static_cast<int>(std::floor(ty));
  const float fx = tx - x0, fy = ty - y0;
  const auto pixel = [&](int px, int py) {
    return image.pixels[static_cast<std::size_t>(wrap(py, image.height)) * image.width +
                        wrap(px, image.width)] / 255.0f;
  };
  return (1.0f - fy) * ((1.0f - fx) * pixel(x0, y0) + fx * pixel(x0 + 1, y0)) +
         fy * ((1.0f - fx) * pixel(x0, y0 + 1) + fx * pixel(x0 + 1, y0 + 1));
}
inline bool verify_and_save(const Image& input, const Image& expected,
                            const std::vector<float>& output, const char* path) {
  Image result;
  result.width = input.width;
  result.height = input.height;
  result.pixels.resize(input.pixels.size());
  std::size_t mismatches = 0;
  for (int y = 0; y < input.height; ++y) {
    for (int x = 0; x < input.width; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * input.width + x;
      if (!std::isfinite(output[i]) || std::fabs(output[i] - reference_pixel(input, x, y)) > kEpsilon) {
        std::cerr << "CPU reference mismatch at (" << x << ", " << y << ")\n"; return false;
      }
      result.pixels[i] = static_cast<unsigned char>(std::clamp(output[i], 0.0f, 1.0f) * 255.0f);
      if (std::fabs(result.pixels[i] / 255.0f - expected.pixels[i] / 255.0f) > kEpsilon) ++mismatches;
    }
  }
  if (!save_pgm(path, result)) return false;
  std::cout << "Wrote " << path << "; reference mismatches: "
            << mismatches << " / " << result.pixels.size() << '\n';
  const bool ok = static_cast<double>(mismatches) < 0.15 * result.pixels.size();
  if (!ok) std::cerr << "Reference image comparison failed\n";
  return ok;
}
}  // namespace texture_image
#endif  // SAMPLES_CPP_0_INTRODUCTION_SIMPLETEXTURE_TEXTURE_IMAGE_H_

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
 * PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "cdpBezierTessellation.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr int kCurveCount = 128;
constexpr int kMaximumSegments = 32;
constexpr int kVerticesPerCurve = kMaximumSegments + 1;

struct QuadraticBezier {
  float2 control[3];
};

__device__ float2 evaluate(const QuadraticBezier& curve, float t) {
  const float one_minus_t = 1.0f - t;
  const float a = one_minus_t * one_minus_t;
  const float b = 2.0f * t * one_minus_t;
  const float c = t * t;
  return make_float2(a * curve.control[0].x + b * curve.control[1].x +
                         c * curve.control[2].x,
                     a * curve.control[0].y + b * curve.control[1].y +
                         c * curve.control[2].y);
}

__device__ int segment_count(const QuadraticBezier& curve) {
  const float dx = curve.control[1].x -
                   0.5f * (curve.control[0].x + curve.control[2].x);
  const float dy = curve.control[1].y -
                   0.5f * (curve.control[0].y + curve.control[2].y);
  const float chord_x = curve.control[2].x - curve.control[0].x;
  const float chord_y = curve.control[2].y - curve.control[0].y;
  const float deviation = sqrtf(dx * dx + dy * dy);
  const float chord = sqrtf(chord_x * chord_x + chord_y * chord_y);
  const float curvature = chord > 1.0e-6f ? deviation / chord : deviation;
  const int count = static_cast<int>(ceilf(curvature * 32.0f)) + 4;
  return max(4, min(count, kMaximumSegments));
}

__global__ void tessellate_curve(const QuadraticBezier* curves, float2* vertices,
                                 int curve_index, int segments) {
  const int vertex_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (vertex_index <= segments) {
    const float t = static_cast<float>(vertex_index) / segments;
    vertices[curve_index * kVerticesPerCurve + vertex_index] =
        evaluate(curves[curve_index], t);
  }
}

__global__ void launch_curve_tessellation(const QuadraticBezier* curves,
                                          float2* vertices, int* segment_counts,
                                          int curve_count) {
  const int curve_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (curve_index >= curve_count) return;
  const int segments = segment_count(curves[curve_index]);
  segment_counts[curve_index] = segments;
  tessellate_curve<<<(segments + 32) / 32, 32>>>(curves, vertices, curve_index,
                                                segments);
}

int select_device() {
  int count = 0;
  cudaError_t status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) {
    std::fprintf(stderr, "SKIP: no CUDA device is available\n");
    return 77;
  }
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(status));
    return 1;
  }
  int device = 0;
  status = cudaGetDevice(&device);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDevice: %s\n", cudaGetErrorString(status));
    return 1;
  }
  cudaDeviceProp properties{};
  status = cudaGetDeviceProperties(&properties, device);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceProperties: %s\n", cudaGetErrorString(status));
    return 1;
  }
  if (properties.major < 3 ||
      (properties.major == 3 && properties.minor < 5)) {
    std::fprintf(stderr, "SKIP: CUDA Dynamic Parallelism needs compute "
                         "capability 3.5 or newer (found %d.%d)\n",
                 properties.major, properties.minor);
    return 77;
  }
  return 0;
}

float2 evaluate_host(const QuadraticBezier& curve, float t) {
  const float one_minus_t = 1.0f - t;
  const float a = one_minus_t * one_minus_t;
  const float b = 2.0f * t * one_minus_t;
  const float c = t * t;
  return make_float2(a * curve.control[0].x + b * curve.control[1].x +
                         c * curve.control[2].x,
                     a * curve.control[0].y + b * curve.control[1].y +
                         c * curve.control[2].y);
}

int segment_count_host(const QuadraticBezier& curve) {
  const float dx = curve.control[1].x -
                   0.5f * (curve.control[0].x + curve.control[2].x);
  const float dy = curve.control[1].y -
                   0.5f * (curve.control[0].y + curve.control[2].y);
  const float chord_x = curve.control[2].x - curve.control[0].x;
  const float chord_y = curve.control[2].y - curve.control[0].y;
  const float deviation = std::sqrt(dx * dx + dy * dy);
  const float chord = std::sqrt(chord_x * chord_x + chord_y * chord_y);
  const float curvature = chord > 1.0e-6f ? deviation / chord : deviation;
  return std::max(4, std::min(static_cast<int>(std::ceil(curvature * 32.0f)) + 4,
                              kMaximumSegments));
}

}  // namespace

int cdp_bezier_tessellation::run() {
  const int device_status = select_device();
  if (device_status != 0) return device_status;

  std::mt19937 generator(435);
  std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
  std::vector<QuadraticBezier> curves(kCurveCount);
  float2 previous = make_float2(0.0f, 0.0f);
  for (auto& curve : curves) {
    curve.control[0] = previous;
    curve.control[1] = make_float2(distribution(generator), distribution(generator));
    curve.control[2] = make_float2(distribution(generator), distribution(generator));
    previous = curve.control[2];
  }
  std::vector<float2> vertices(kCurveCount * kVerticesPerCurve);
  std::vector<int> segment_counts(kCurveCount, 0);

  QuadraticBezier* device_curves = nullptr;
  float2* device_vertices = nullptr;
  int* device_counts = nullptr;
  cudaError_t status =
      cudaMalloc(&device_curves, curves.size() * sizeof(curves.front()));
  if (status == cudaSuccess) {
    status = cudaMalloc(&device_vertices, vertices.size() * sizeof(vertices.front()));
  }
  if (status == cudaSuccess) {
    status = cudaMalloc(&device_counts,
                        segment_counts.size() * sizeof(segment_counts.front()));
  }
  if (status == cudaSuccess) {
    status = cudaMemcpy(device_curves, curves.data(),
                        curves.size() * sizeof(curves.front()),
                        cudaMemcpyHostToDevice);
  }
  if (status == cudaSuccess) {
    launch_curve_tessellation<<<1, kCurveCount>>>(
        device_curves, device_vertices, device_counts, kCurveCount);
    status = cudaGetLastError();
  }
  if (status == cudaSuccess) status = cudaDeviceSynchronize();
  if (status == cudaSuccess) {
    status = cudaMemcpy(vertices.data(), device_vertices,
                        vertices.size() * sizeof(vertices.front()),
                        cudaMemcpyDeviceToHost);
  }
  if (status == cudaSuccess) {
    status = cudaMemcpy(segment_counts.data(), device_counts,
                        segment_counts.size() * sizeof(segment_counts.front()),
                        cudaMemcpyDeviceToHost);
  }
  if (device_counts != nullptr) {
    const cudaError_t free_status = cudaFree(device_counts);
    if (status == cudaSuccess) status = free_status;
  }
  if (device_vertices != nullptr) {
    const cudaError_t free_status = cudaFree(device_vertices);
    if (status == cudaSuccess) status = free_status;
  }
  if (device_curves != nullptr) {
    const cudaError_t free_status = cudaFree(device_curves);
    if (status == cudaSuccess) status = free_status;
  }
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA Bezier tessellation failed: %s\n",
                 cudaGetErrorString(status));
    return 1;
  }

  std::size_t generated_vertices = 0;
  for (int curve_index = 0; curve_index < kCurveCount; ++curve_index) {
    const int segments = segment_counts[curve_index];
    if (segments != segment_count_host(curves[curve_index]) || segments < 4 ||
        segments > kMaximumSegments) {
      std::fprintf(stderr, "FAIL: invalid tessellation count for curve %d\n",
                   curve_index);
      return 1;
    }
    generated_vertices += static_cast<std::size_t>(segments + 1);
    for (int j = 0; j <= segments; ++j) {
      const float2 expected =
          evaluate_host(curves[curve_index], static_cast<float>(j) / segments);
      const float2 actual =
          vertices[curve_index * kVerticesPerCurve + j];
      if (!std::isfinite(actual.x) || !std::isfinite(actual.y) ||
          std::abs(actual.x - expected.x) > 2.0e-6f ||
          std::abs(actual.y - expected.y) > 2.0e-6f) {
        std::fprintf(stderr, "FAIL: curve %d vertex %d does not match the "
                             "quadratic Bezier equation\n",
                     curve_index, j);
        return 1;
      }
    }
  }
  std::printf("PASS: device children tessellated %d curves into %zu validated "
              "vertices\n",
              kCurveCount, generated_vertices);
  return 0;
}

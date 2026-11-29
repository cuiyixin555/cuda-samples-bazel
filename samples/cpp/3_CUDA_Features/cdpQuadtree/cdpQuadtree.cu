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

#include "cdpQuadtree.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr int kPointCount = 2048;
constexpr int kMaximumDepth = 5;
constexpr int kMinimumLeafSize = 20;
constexpr int kNodeCapacity = (1 + 4 + 16 + 64 + 256 + 1024);

struct Point {
  float x;
  float y;
  int id;
};

struct QuadtreeNode {
  int begin;
  int end;
  int depth;
  int initialized;
  float min_x;
  float min_y;
  float max_x;
  float max_y;
};

__global__ void build_quadtree(QuadtreeNode* nodes, Point* points_a,
                               Point* points_b, int first_node, int depth,
                               int max_depth, int min_leaf_size,
                               int input_selector);

__global__ void build_quadtree(QuadtreeNode* nodes, Point* points_a,
                               Point* points_b, int first_node, int depth,
                               int max_depth, int min_leaf_size,
                               int input_selector) {
  if (threadIdx.x != 0) return;
  const int node_index = first_node + blockIdx.x;
  QuadtreeNode& node = nodes[node_index];
  if (depth >= max_depth || node.end - node.begin <= min_leaf_size) return;

  Point* input = input_selector == 0 ? points_a : points_b;
  Point* output = input_selector == 0 ? points_b : points_a;
  const float center_x = 0.5f * (node.min_x + node.max_x);
  const float center_y = 0.5f * (node.min_y + node.max_y);
  int counts[4] = {0, 0, 0, 0};
  for (int i = node.begin; i < node.end; ++i) {
    const Point& point = input[i];
    const int quadrant = (point.x >= center_x ? 1 : 0) +
                         (point.y < center_y ? 2 : 0);
    ++counts[quadrant];
  }

  int starts[4];
  starts[0] = node.begin;
  for (int q = 1; q < 4; ++q) starts[q] = starts[q - 1] + counts[q - 1];
  int offsets[4] = {starts[0], starts[1], starts[2], starts[3]};
  for (int i = node.begin; i < node.end; ++i) {
    const Point point = input[i];
    const int quadrant = (point.x >= center_x ? 1 : 0) +
                         (point.y < center_y ? 2 : 0);
    output[offsets[quadrant]++] = point;
  }

  const float child_min_x[4] = {node.min_x, center_x, node.min_x, center_x};
  const float child_min_y[4] = {center_y, center_y, node.min_y, node.min_y};
  const float child_max_x[4] = {center_x, node.max_x, center_x, node.max_x};
  const float child_max_y[4] = {node.max_y, node.max_y, center_y, center_y};
  for (int q = 0; q < 4; ++q) {
    QuadtreeNode& child = nodes[4 * node_index + 1 + q];
    child.begin = starts[q];
    child.end = starts[q] + counts[q];
    child.depth = depth + 1;
    child.initialized = 1;
    child.min_x = child_min_x[q];
    child.min_y = child_min_y[q];
    child.max_x = child_max_x[q];
    child.max_y = child_max_y[q];
  }

  build_quadtree<<<4, 1>>>(nodes, points_a, points_b, 4 * node_index + 1,
                           depth + 1, max_depth, min_leaf_size,
                           1 - input_selector);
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

bool in_bounds(const Point& point, const QuadtreeNode& node) {
  return point.x >= node.min_x && point.x < node.max_x &&
         point.y >= node.min_y && point.y < node.max_y;
}

bool validate_node(int index, int depth, const QuadtreeNode* nodes,
                   const std::vector<Point>& points_a,
                   const std::vector<Point>& points_b,
                   const std::vector<Point>& original,
                   std::vector<bool>& seen, int& leaf_count) {
  if (index < 0 || index >= kNodeCapacity) return false;
  const QuadtreeNode& node = nodes[index];
  if (!node.initialized || node.depth != depth || node.begin < 0 ||
      node.end < node.begin || node.end > kPointCount) {
    return false;
  }

  if (depth == kMaximumDepth || node.end - node.begin <= kMinimumLeafSize) {
    ++leaf_count;
    const std::vector<Point>& points = (depth % 2 == 0) ? points_a : points_b;
    for (int i = node.begin; i < node.end; ++i) {
      const Point& point = points[i];
      if (point.id < 0 || point.id >= kPointCount || seen[point.id] ||
          !in_bounds(point, node)) {
        return false;
      }
      const Point& expected = original[point.id];
      if (point.x != expected.x || point.y != expected.y) return false;
      seen[point.id] = true;
    }
    return true;
  }

  int next = node.begin;
  for (int q = 0; q < 4; ++q) {
    const int child_index = 4 * index + 1 + q;
    if (child_index >= kNodeCapacity) return false;
    const QuadtreeNode& child = nodes[child_index];
    if (child.begin != next || child.end < child.begin) return false;
    next = child.end;
  }
  if (next != node.end) return false;
  for (int q = 0; q < 4; ++q) {
    if (!validate_node(4 * index + 1 + q, depth + 1, nodes, points_a,
                       points_b, original, seen, leaf_count)) {
      return false;
    }
  }
  return true;
}

}  // namespace

int cdp_quadtree::run() {
  const int device_status = select_device();
  if (device_status != 0) return device_status;

  std::mt19937 generator(7463);
  std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
  std::vector<Point> original(kPointCount);
  for (int i = 0; i < kPointCount; ++i) {
    original[i] = {distribution(generator), distribution(generator), i};
  }
  std::vector<Point> points_a = original;
  std::vector<Point> points_b(kPointCount);
  std::vector<QuadtreeNode> nodes(kNodeCapacity);
  nodes[0] = {0, kPointCount, 0, 1, 0.0f, 0.0f, 1.0f, 1.0f};

  Point* device_points_a = nullptr;
  Point* device_points_b = nullptr;
  QuadtreeNode* device_nodes = nullptr;
  cudaError_t status = cudaMalloc(&device_points_a, kPointCount * sizeof(Point));
  if (status == cudaSuccess) {
    status = cudaMalloc(&device_points_b, kPointCount * sizeof(Point));
  }
  if (status == cudaSuccess) {
    status = cudaMalloc(&device_nodes, kNodeCapacity * sizeof(QuadtreeNode));
  }
  if (status == cudaSuccess) {
    status = cudaMemcpy(device_points_a, points_a.data(),
                        kPointCount * sizeof(Point), cudaMemcpyHostToDevice);
  }
  if (status == cudaSuccess) {
    status = cudaMemset(device_nodes, 0, kNodeCapacity * sizeof(QuadtreeNode));
  }
  if (status == cudaSuccess) {
    status = cudaMemcpy(device_nodes, nodes.data(), sizeof(QuadtreeNode),
                        cudaMemcpyHostToDevice);
  }
  if (status == cudaSuccess) {
    build_quadtree<<<1, 1>>>(device_nodes, device_points_a, device_points_b, 0,
                             0, kMaximumDepth, kMinimumLeafSize, 0);
    status = cudaGetLastError();
  }
  if (status == cudaSuccess) status = cudaDeviceSynchronize();
  if (status == cudaSuccess) {
    status = cudaMemcpy(points_a.data(), device_points_a,
                        kPointCount * sizeof(Point), cudaMemcpyDeviceToHost);
  }
  if (status == cudaSuccess) {
    status = cudaMemcpy(points_b.data(), device_points_b,
                        kPointCount * sizeof(Point), cudaMemcpyDeviceToHost);
  }
  if (status == cudaSuccess) {
    status = cudaMemcpy(nodes.data(), device_nodes,
                        kNodeCapacity * sizeof(QuadtreeNode),
                        cudaMemcpyDeviceToHost);
  }
  if (device_nodes != nullptr) {
    const cudaError_t free_status = cudaFree(device_nodes);
    if (status == cudaSuccess) status = free_status;
  }
  if (device_points_b != nullptr) {
    const cudaError_t free_status = cudaFree(device_points_b);
    if (status == cudaSuccess) status = free_status;
  }
  if (device_points_a != nullptr) {
    const cudaError_t free_status = cudaFree(device_points_a);
    if (status == cudaSuccess) status = free_status;
  }
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA quadtree build failed: %s\n",
                 cudaGetErrorString(status));
    return 1;
  }

  std::vector<bool> seen(kPointCount, false);
  int leaf_count = 0;
  if (!validate_node(0, 0, nodes.data(), points_a, points_b, original, seen,
                     leaf_count) ||
      std::find(seen.begin(), seen.end(), false) != seen.end()) {
    std::fprintf(stderr, "FAIL: tree ranges, quadrant membership, or point "
                         "permutation is invalid\n");
    return 1;
  }
  std::printf("PASS: recursively built a quadtree for %d points; validated "
              "%d leaves and every point exactly once\n",
              kPointCount, leaf_count);
  return 0;
}

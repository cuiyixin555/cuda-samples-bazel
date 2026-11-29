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

#include "marchingCubes.h"

#include <cuda_runtime.h>

#include <numeric>
#include <vector>

namespace {
struct Vec3 {
  float x, y, z;
};

__host__ __device__ float scalar_at(int x, int y, int z, int dim) {
  const float fx = 2.0f * x / (dim - 1) - 1.0f;
  const float fy = 2.0f * y / (dim - 1) - 1.0f;
  const float fz = 2.0f * z / (dim - 1) - 1.0f;
  return fx * fx + fy * fy + fz * fz - 0.62f;
}

__host__ __device__ Vec3 interpolate(Vec3 a, Vec3 b, float va, float vb) {
  const float t = va / (va - vb);
  return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y),
          a.z + t * (b.z - a.z)};
}

__host__ __device__ unsigned int extract_cell(const float* values,
                                               const Vec3* points,
                                               Vec3* output) {
  constexpr int tetrahedra[6][4] = {
      {0, 5, 1, 6}, {0, 1, 2, 6}, {0, 2, 3, 6},
      {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6}};
  constexpr int edges[6][2] = {{0, 1}, {0, 2}, {0, 3},
                                {1, 2}, {1, 3}, {2, 3}};
  unsigned int vertex_count = 0;
  for (int t = 0; t < 6; ++t) {
    Vec3 intersections[4];
    int intersection_count = 0;
    for (int edge = 0; edge < 6; ++edge) {
      const int a = tetrahedra[t][edges[edge][0]];
      const int b = tetrahedra[t][edges[edge][1]];
      if ((values[a] < 0.0f) != (values[b] < 0.0f)) {
        intersections[intersection_count++] =
            interpolate(points[a], points[b], values[a], values[b]);
      }
    }
    if (intersection_count == 3) {
      output[vertex_count++] = intersections[0];
      output[vertex_count++] = intersections[1];
      output[vertex_count++] = intersections[2];
    } else if (intersection_count == 4) {
      output[vertex_count++] = intersections[0];
      output[vertex_count++] = intersections[1];
      output[vertex_count++] = intersections[3];
      output[vertex_count++] = intersections[0];
      output[vertex_count++] = intersections[3];
      output[vertex_count++] = intersections[2];
    }
  }
  return vertex_count;
}

__global__ void classify_cells(unsigned int* counts, Vec3* output, int dim,
                               int cells) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= cells) return;
  const int side = dim - 1;
  const int x = index % side;
  const int y = (index / side) % side;
  const int z = index / (side * side);
  const int ox[8] = {0, 1, 1, 0, 0, 1, 1, 0};
  const int oy[8] = {0, 0, 1, 1, 0, 0, 1, 1};
  const int oz[8] = {0, 0, 0, 0, 1, 1, 1, 1};
  float values[8];
  Vec3 points[8];
  for (int corner = 0; corner < 8; ++corner) {
    values[corner] = scalar_at(x + ox[corner], y + oy[corner], z + oz[corner],
                               dim);
    points[corner] = {
        -1.0f + 2.0f * (x + ox[corner]) / (dim - 1),
        -1.0f + 2.0f * (y + oy[corner]) / (dim - 1),
        -1.0f + 2.0f * (z + oz[corner]) / (dim - 1)};
  }
  counts[index] = extract_cell(values, points, output + index * 36);
}
}  // namespace

namespace marching_cubes {
bool run_demo() {
  constexpr int dim = 12;
  constexpr int side = dim - 1;
  constexpr int cells = side * side * side;
  std::vector<unsigned int> reference_counts(cells), gpu_counts(cells);
  std::vector<Vec3> reference_vertices(cells * 36), gpu_vertices(cells * 36);
  const int ox[8] = {0, 1, 1, 0, 0, 1, 1, 0};
  const int oy[8] = {0, 0, 1, 1, 0, 0, 1, 1};
  const int oz[8] = {0, 0, 0, 0, 1, 1, 1, 1};
  for (int index = 0; index < cells; ++index) {
    const int x = index % side, y = (index / side) % side;
    const int z = index / (side * side);
    float values[8];
    Vec3 points[8];
    for (int corner = 0; corner < 8; ++corner) {
      values[corner] =
          scalar_at(x + ox[corner], y + oy[corner], z + oz[corner], dim);
      points[corner] = {
          -1.0f + 2.0f * (x + ox[corner]) / (dim - 1),
          -1.0f + 2.0f * (y + oy[corner]) / (dim - 1),
          -1.0f + 2.0f * (z + oz[corner]) / (dim - 1)};
    }
    reference_counts[index] = extract_cell(
        values, points, reference_vertices.data() + index * 36);
  }
  unsigned int* device_counts = nullptr;
  Vec3* device_vertices = nullptr;
  const size_t count_bytes = cells * sizeof(unsigned int);
  const size_t vertex_bytes = cells * 36 * sizeof(Vec3);
  if (cudaMalloc(&device_counts, count_bytes) != cudaSuccess ||
      cudaMalloc(&device_vertices, vertex_bytes) != cudaSuccess) {
    if (device_counts) cudaFree(device_counts);
    if (device_vertices) cudaFree(device_vertices);
    return false;
  }
  classify_cells<<<(cells + 127) / 128, 128>>>(device_counts, device_vertices,
                                               dim, cells);
  bool ok = cudaGetLastError() == cudaSuccess &&
            cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(gpu_counts.data(), device_counts, count_bytes,
                       cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(gpu_vertices.data(), device_vertices, vertex_bytes,
                       cudaMemcpyDeviceToHost) == cudaSuccess;
  cudaFree(device_counts);
  cudaFree(device_vertices);
  if (!ok || gpu_counts != reference_counts ||
      std::accumulate(gpu_counts.begin(), gpu_counts.end(), 0u) == 0) {
    return false;
  }
  for (int cell = 0; cell < cells; ++cell) {
    for (unsigned int vertex = 0; vertex < gpu_counts[cell]; ++vertex) {
      const Vec3 gpu = gpu_vertices[cell * 36 + vertex];
      const Vec3 cpu = reference_vertices[cell * 36 + vertex];
      if (fabsf(gpu.x - cpu.x) > 1.0e-5f ||
          fabsf(gpu.y - cpu.y) > 1.0e-5f ||
          fabsf(gpu.z - cpu.z) > 1.0e-5f) {
        return false;
      }
    }
  }
  return true;
}
}  // namespace marching_cubes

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

#include "nbody.h"

#include <cuda_runtime.h>

#include <cmath>
#include <vector>

namespace {
struct Body {
  float x, y, z, mass;
};
struct Velocity {
  float x, y, z;
};

__global__ void advance_bodies(const Body* positions, const Velocity* velocities,
                               Body* next_positions, Velocity* next_velocities,
                               int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float ax = 0.0f, ay = 0.0f, az = 0.0f;
  for (int j = 0; j < count; ++j) {
    const float dx = positions[j].x - positions[i].x;
    const float dy = positions[j].y - positions[i].y;
    const float dz = positions[j].z - positions[i].z;
    const float distance_squared = dx * dx + dy * dy + dz * dz + 1.0e-4f;
    const float inverse_distance = 1.0f / sqrtf(distance_squared);
    const float scale = positions[j].mass * inverse_distance *
                        inverse_distance * inverse_distance;
    ax += dx * scale;
    ay += dy * scale;
    az += dz * scale;
  }
  constexpr float dt = 0.01f, damping = 0.995f;
  Velocity velocity{(velocities[i].x + ax * dt) * damping,
                    (velocities[i].y + ay * dt) * damping,
                    (velocities[i].z + az * dt) * damping};
  next_velocities[i] = velocity;
  next_positions[i] = {positions[i].x + velocity.x * dt,
                       positions[i].y + velocity.y * dt,
                       positions[i].z + velocity.z * dt, positions[i].mass};
}

void cpu_step(const std::vector<Body>& positions,
              const std::vector<Velocity>& velocities,
              std::vector<Body>* next_positions,
              std::vector<Velocity>* next_velocities) {
  constexpr float dt = 0.01f, damping = 0.995f;
  for (int i = 0; i < static_cast<int>(positions.size()); ++i) {
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int j = 0; j < static_cast<int>(positions.size()); ++j) {
      const float dx = positions[j].x - positions[i].x;
      const float dy = positions[j].y - positions[i].y;
      const float dz = positions[j].z - positions[i].z;
      const float distance_squared = dx * dx + dy * dy + dz * dz + 1.0e-4f;
      const float inverse_distance = 1.0f / std::sqrt(distance_squared);
      const float scale = positions[j].mass * inverse_distance *
                          inverse_distance * inverse_distance;
      ax += dx * scale;
      ay += dy * scale;
      az += dz * scale;
    }
    const Velocity velocity{(velocities[i].x + ax * dt) * damping,
                            (velocities[i].y + ay * dt) * damping,
                            (velocities[i].z + az * dt) * damping};
    (*next_velocities)[i] = velocity;
    (*next_positions)[i] = {positions[i].x + velocity.x * dt,
                            positions[i].y + velocity.y * dt,
                            positions[i].z + velocity.z * dt, positions[i].mass};
  }
}
}  // namespace

namespace nbody {
bool run_demo() {
  constexpr int count = 48;
  std::vector<Body> initial(count), reference_positions(count), gpu_positions(count);
  std::vector<Velocity> initial_velocities(count), reference_velocities(count),
      gpu_velocities(count);
  for (int i = 0; i < count; ++i) {
    initial[i] = {0.8f * std::sin(i * 0.31f), 0.8f * std::cos(i * 0.17f),
                  0.5f * std::sin(i * 0.11f), 0.5f + (i % 7) * 0.1f};
    initial_velocities[i] = {0.002f * (i % 5 - 2), 0.001f * (i % 3 - 1),
                             -0.0015f * (i % 7 - 3)};
  }
  cpu_step(initial, initial_velocities, &reference_positions,
           &reference_velocities);

  Body *d_positions = nullptr, *d_next_positions = nullptr;
  Velocity *d_velocities = nullptr, *d_next_velocities = nullptr;
  const size_t body_bytes = count * sizeof(Body);
  const size_t velocity_bytes = count * sizeof(Velocity);
  if (cudaMalloc(&d_positions, body_bytes) != cudaSuccess ||
      cudaMalloc(&d_next_positions, body_bytes) != cudaSuccess ||
      cudaMalloc(&d_velocities, velocity_bytes) != cudaSuccess ||
      cudaMalloc(&d_next_velocities, velocity_bytes) != cudaSuccess) {
    if (d_positions) cudaFree(d_positions);
    if (d_next_positions) cudaFree(d_next_positions);
    if (d_velocities) cudaFree(d_velocities);
    if (d_next_velocities) cudaFree(d_next_velocities);
    return false;
  }
  bool ok = cudaMemcpy(d_positions, initial.data(), body_bytes,
                       cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_velocities, initial_velocities.data(), velocity_bytes,
                       cudaMemcpyHostToDevice) == cudaSuccess;
  if (ok) {
    advance_bodies<<<(count + 127) / 128, 128>>>(
        d_positions, d_velocities, d_next_positions, d_next_velocities, count);
    ok = cudaGetLastError() == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess &&
         cudaMemcpy(gpu_positions.data(), d_next_positions, body_bytes,
                    cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(gpu_velocities.data(), d_next_velocities, velocity_bytes,
                    cudaMemcpyDeviceToHost) == cudaSuccess;
  }
  cudaFree(d_positions);
  cudaFree(d_next_positions);
  cudaFree(d_velocities);
  cudaFree(d_next_velocities);
  if (!ok) return false;
  for (int i = 0; i < count; ++i) {
    const float differences[] = {
        std::fabs(gpu_positions[i].x - reference_positions[i].x),
        std::fabs(gpu_positions[i].y - reference_positions[i].y),
        std::fabs(gpu_positions[i].z - reference_positions[i].z),
        std::fabs(gpu_positions[i].mass - reference_positions[i].mass),
        std::fabs(gpu_velocities[i].x - reference_velocities[i].x),
        std::fabs(gpu_velocities[i].y - reference_velocities[i].y),
        std::fabs(gpu_velocities[i].z - reference_velocities[i].z)};
    for (float difference : differences) {
      if (difference > 2.0e-5f) return false;
    }
  }
  return true;
}
}  // namespace nbody

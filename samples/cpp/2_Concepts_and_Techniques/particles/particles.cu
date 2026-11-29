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
 * PURPOSE ARE DISCLAIMED.
 */
#include "particles.h"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <vector>

namespace particles {
namespace {
constexpr int kGridSize = 16;
constexpr int kSteps = 32;
constexpr float kDeltaTime = 0.001f;
constexpr float kGravity = -9.8f;
constexpr float kGlobalDamping = 0.999f;
constexpr float kBoundaryDamping = -0.5f;
constexpr float kParticleRadius = 0.01f;

struct Particle {
  float x, y, z;
  float vx, vy, vz;
  int cell_hash;
};

__host__ __device__ int grid_hash(float x, float y, float z) {
  int gx = static_cast<int>(floorf((x + 1.0f) * (kGridSize * 0.5f)));
  int gy = static_cast<int>(floorf((y + 1.0f) * (kGridSize * 0.5f)));
  int gz = static_cast<int>(floorf((z + 1.0f) * (kGridSize * 0.5f)));
  gx = gx < 0 ? 0 : (gx >= kGridSize ? kGridSize - 1 : gx);
  gy = gy < 0 ? 0 : (gy >= kGridSize ? kGridSize - 1 : gy);
  gz = gz < 0 ? 0 : (gz >= kGridSize ? kGridSize - 1 : gz);
  return (gz * kGridSize + gy) * kGridSize + gx;
}

__device__ void advance_particle(Particle& particle) {
  particle.vy += kGravity * kDeltaTime;
  particle.vx *= kGlobalDamping;
  particle.vy *= kGlobalDamping;
  particle.vz *= kGlobalDamping;
  particle.x += particle.vx * kDeltaTime;
  particle.y += particle.vy * kDeltaTime;
  particle.z += particle.vz * kDeltaTime;

  const float lower = -1.0f + kParticleRadius;
  const float upper = 1.0f - kParticleRadius;
  if (particle.x > upper) { particle.x = upper; particle.vx *= kBoundaryDamping; }
  if (particle.x < lower) { particle.x = lower; particle.vx *= kBoundaryDamping; }
  if (particle.y > upper) { particle.y = upper; particle.vy *= kBoundaryDamping; }
  if (particle.y < lower) { particle.y = lower; particle.vy *= kBoundaryDamping; }
  if (particle.z > upper) { particle.z = upper; particle.vz *= kBoundaryDamping; }
  if (particle.z < lower) { particle.z = lower; particle.vz *= kBoundaryDamping; }
  particle.cell_hash = grid_hash(particle.x, particle.y, particle.z);
}

__global__ void simulate_particles(Particle* particles, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) advance_particle(particles[index]);
}

bool check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return true;
  std::cerr << operation << " failed: " << cudaGetErrorString(status) << '\n';
  return false;
}

Particle initial_particle(int index) {
  const int x = index % 32;
  const int y = (index / 32) % 32;
  const int z = (index / (32 * 32)) % 32;
  const float scale = 1.6f / 31.0f;
  Particle particle{
      -0.8f + x * scale,
      -0.8f + y * scale,
      -0.8f + z * scale,
      (static_cast<int>((index * 17) % 101) - 50) * 0.0001f,
      (static_cast<int>((index * 29) % 101) - 50) * 0.0001f,
      (static_cast<int>((index * 43) % 101) - 50) * 0.0001f,
      0};
  particle.cell_hash = grid_hash(particle.x, particle.y, particle.z);
  return particle;
}

void advance_particle_cpu(Particle& particle) {
  particle.vy += kGravity * kDeltaTime;
  particle.vx *= kGlobalDamping;
  particle.vy *= kGlobalDamping;
  particle.vz *= kGlobalDamping;
  particle.x += particle.vx * kDeltaTime;
  particle.y += particle.vy * kDeltaTime;
  particle.z += particle.vz * kDeltaTime;

  const float lower = -1.0f + kParticleRadius;
  const float upper = 1.0f - kParticleRadius;
  if (particle.x > upper) { particle.x = upper; particle.vx *= kBoundaryDamping; }
  if (particle.x < lower) { particle.x = lower; particle.vx *= kBoundaryDamping; }
  if (particle.y > upper) { particle.y = upper; particle.vy *= kBoundaryDamping; }
  if (particle.y < lower) { particle.y = lower; particle.vy *= kBoundaryDamping; }
  if (particle.z > upper) { particle.z = upper; particle.vz *= kBoundaryDamping; }
  if (particle.z < lower) { particle.z = lower; particle.vz *= kBoundaryDamping; }
  particle.cell_hash = grid_hash(particle.x, particle.y, particle.z);
}

bool close_enough(float actual, float expected) {
  return std::fabs(actual - expected) <= 2.0e-5f;
}
}  // namespace

int run_demo(int particle_count) {
  int device_count = 0;
  const cudaError_t device_status = cudaGetDeviceCount(&device_count);
  if (device_status == cudaErrorNoDevice || device_status == cudaErrorInsufficientDriver ||
      (device_status == cudaSuccess && device_count == 0)) {
    cudaGetLastError();
    std::puts("SKIP: no usable CUDA device for particle simulation (exit 77)");
    return 77;
  }
  if (!check(device_status, "cudaGetDeviceCount")) return EXIT_FAILURE;

  std::vector<Particle> expected(particle_count);
  for (int i = 0; i < particle_count; ++i) expected[i] = initial_particle(i);

  Particle* device_particles = nullptr;
  bool ok = check(cudaMalloc(reinterpret_cast<void**>(&device_particles),
                             expected.size() * sizeof(Particle)),
                  "cudaMalloc(particles)") &&
            check(cudaMemcpy(device_particles, expected.data(), expected.size() * sizeof(Particle),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy(particles)");
  for (int step = 0; ok && step < kSteps; ++step) {
    simulate_particles<<<(particle_count + 255) / 256, 256>>>(device_particles, particle_count);
    ok = check(cudaGetLastError(), "simulate_particles") &&
         check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    for (Particle& particle : expected) advance_particle_cpu(particle);
  }

  std::vector<Particle> actual(particle_count);
  if (ok) {
    ok = check(cudaMemcpy(actual.data(), device_particles, actual.size() * sizeof(Particle),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy(results)");
  }
  if (device_particles) {
    ok = check(cudaFree(device_particles), "cudaFree(particles)") && ok;
  }
  for (int i = 0; ok && i < particle_count; ++i) {
    const Particle& a = actual[i];
    const Particle& e = expected[i];
    if (!close_enough(a.x, e.x) || !close_enough(a.y, e.y) || !close_enough(a.z, e.z) ||
        !close_enough(a.vx, e.vx) || !close_enough(a.vy, e.vy) || !close_enough(a.vz, e.vz) ||
        a.cell_hash != e.cell_hash) {
      std::cerr << "Particle simulation mismatch at index " << i << '\n';
      ok = false;
    }
  }
  if (ok) {
    std::printf("particles PASSED: %d particles, %d simulation steps, uniform-grid cell hashes verified\n",
                particle_count, kSteps);
    std::puts("Note: this headless build omits the original interactive OpenGL renderer and particle collisions.");
  }
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
}

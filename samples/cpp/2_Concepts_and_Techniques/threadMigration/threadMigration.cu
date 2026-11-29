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
#include "threadMigration.h"
#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

namespace {
__global__ void kernelFunction(int* out) {
  out[threadIdx.x] = 32 - threadIdx.x;
}
}
namespace threadMigration {
int run_demo(int threads_per_device) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::puts("SKIP: no CUDA device (exit 77)");
    return 77;
  }
  std::atomic<int> launches{0};
  std::vector<std::thread> threads;
  for (int device = 0; device < devices; ++device)
    for (int t = 0; t < threads_per_device; ++t)
      threads.emplace_back([&, device, t] {
        if (cudaSetDevice(device) != cudaSuccess) return;
        int* data = nullptr;
        if (cudaMallocManaged(&data, 32 * sizeof(int)) != cudaSuccess) return;
        kernelFunction<<<1, 32>>>(data);
        if (cudaDeviceSynchronize() == cudaSuccess) {
          bool ok = true;
          for (int i = 0; i < 32; ++i) if (data[i] != 32-i) ok = false;
          if (ok) launches.fetch_add(1);
        }
        cudaFree(data);
        std::printf("<CUDA Device=%d, Thread=%d> - ThreadProc() Finished\n", device, t);
      });
  for (auto& thread : threads) thread.join();
  int expected = devices * threads_per_device;
  std::printf("ThreadLaunchCount: %d/%d\n", launches.load(), expected);
  if (launches.load() != expected) return 1;
  std::puts("threadMigration PASSED");
  return 0;
}
}

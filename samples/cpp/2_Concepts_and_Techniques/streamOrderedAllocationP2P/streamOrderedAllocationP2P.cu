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
#include "streamOrderedAllocationP2P.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

namespace {
__global__ void scale(const int* src, int* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i] * 2;
}
bool check(cudaError_t e, const char* op) {
  if (e == cudaSuccess) return true;
  std::fprintf(stderr, "%s failed: %s\n", op, cudaGetErrorString(e));
  return false;
}
}
namespace streamOrderedAllocationP2P {
int run_demo() {
  int devices = 0;
  const cudaError_t count_status = cudaGetDeviceCount(&devices);
  if (count_status == cudaErrorNoDevice || (count_status == cudaSuccess && devices < 2)) {
    std::puts("SKIP: at least two CUDA devices are required (exit 77)");
    return 77;
  }
  if (!check(count_status, "cudaGetDeviceCount")) return 1;
  int dev0 = -1, dev1 = -1;
  for (int i = 0; i < devices; ++i)
    for (int j = i + 1; j < devices; ++j) {
      int pi = 0, pj = 0, pools0 = 0, pools1 = 0;
      if (!check(cudaDeviceGetAttribute(&pools0, cudaDevAttrMemoryPoolsSupported, i),
                 "cudaDevAttrMemoryPoolsSupported") ||
          !check(cudaDeviceGetAttribute(&pools1, cudaDevAttrMemoryPoolsSupported, j),
                 "cudaDevAttrMemoryPoolsSupported") ||
          !check(cudaDeviceCanAccessPeer(&pi, i, j), "cudaDeviceCanAccessPeer") ||
          !check(cudaDeviceCanAccessPeer(&pj, j, i), "cudaDeviceCanAccessPeer")) return 1;
      if (pi && pj && pools0 && pools1) { dev0 = i; dev1 = j; break; }
    }
  if (dev0 < 0) {
    std::puts("SKIP: no peer-capable pair of memory-pool-capable GPUs (exit 77)");
    return 77;
  }
  const int n = 1048576;
  size_t bytes = n * sizeof(int);
  std::vector<int> in(n), out(n);
  for (int i = 0; i < n; ++i) in[i] = i;
  cudaStream_t s0 = nullptr, s1 = nullptr;
  cudaEvent_t event = nullptr;
  int *src = nullptr, *dst = nullptr;
  bool ok = check(cudaSetDevice(dev0), "cudaSetDevice(dev0)") &&
            check(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "cudaStreamCreate(dev0)") &&
            check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreate") &&
            check(cudaMallocAsync(&src, bytes, s0), "cudaMallocAsync(src)") &&
            check(cudaMemcpyAsync(src, in.data(), bytes, cudaMemcpyHostToDevice, s0),
                  "cudaMemcpyAsync(input)") &&
            check(cudaEventRecord(event, s0), "cudaEventRecord");
  if (ok) {
    ok = check(cudaSetDevice(dev1), "cudaSetDevice(dev1)") &&
         check(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "cudaStreamCreate(dev1)") &&
         check(cudaMallocAsync(&dst, bytes, s1), "cudaMallocAsync(dst)");
  }
  if (ok) {
    cudaMemPool_t pool = nullptr;
    cudaMemAccessDesc desc{};
    desc.location.type = cudaMemLocationTypeDevice;
    desc.location.id = dev1;
    desc.flags = cudaMemAccessFlagsProtReadWrite;
    ok = check(cudaSetDevice(dev0), "cudaSetDevice(pool)") &&
         check(cudaDeviceGetDefaultMemPool(&pool, dev0), "cudaDeviceGetDefaultMemPool") &&
         check(cudaMemPoolSetAccess(pool, &desc, 1), "cudaMemPoolSetAccess") &&
         check(cudaSetDevice(dev1), "cudaSetDevice(kernel)") &&
         check(cudaStreamWaitEvent(s1, event, 0), "cudaStreamWaitEvent");
  }
  if (ok) {
    scale<<<(n + 255) / 256, 256, 0, s1>>>(src, dst, n);
    ok = check(cudaGetLastError(), "scale") &&
         check(cudaMemcpyAsync(out.data(), dst, bytes, cudaMemcpyDeviceToHost, s1),
               "cudaMemcpyAsync(output)") &&
         check(cudaStreamSynchronize(s1), "cudaStreamSynchronize(dev1)");
  }
  if (ok) {
    for (int i = 0; i < n; ++i) {
      if (out[i] != in[i] * 2) {
        std::fprintf(stderr, "P2P result mismatch at %d: got %d expected %d\n",
                     i, out[i], in[i] * 2);
        ok = false;
        break;
      }
    }
  }
  if (s1) {
    ok = check(cudaSetDevice(dev1), "cudaSetDevice(sync dev1)") && ok;
    ok = check(cudaStreamSynchronize(s1), "cudaStreamSynchronize(dev1)") && ok;
  }
  if (s0) {
    ok = check(cudaSetDevice(dev0), "cudaSetDevice(sync dev0)") && ok;
    ok = check(cudaStreamSynchronize(s0), "cudaStreamSynchronize(dev0)") && ok;
  }
  if (s0 && src) {
    ok = check(cudaSetDevice(dev0), "cudaSetDevice(free src)") && ok;
    ok = check(cudaFreeAsync(src, s0), "cudaFreeAsync(src)") && ok;
  }
  if (s1 && dst) {
    ok = check(cudaSetDevice(dev1), "cudaSetDevice(free dst)") && ok;
    ok = check(cudaFreeAsync(dst, s1), "cudaFreeAsync(dst)") && ok;
  }
  if (s0) ok = check(cudaSetDevice(dev0), "cudaSetDevice(free sync dev0)") && ok;
  if (s0) ok = check(cudaStreamSynchronize(s0), "cudaStreamSynchronize(free dev0)") && ok;
  if (s1) ok = check(cudaSetDevice(dev1), "cudaSetDevice(free sync dev1)") && ok;
  if (s1) ok = check(cudaStreamSynchronize(s1), "cudaStreamSynchronize(free dev1)") && ok;
  if (s0) ok = check(cudaStreamDestroy(s0), "cudaStreamDestroy(dev0)") && ok;
  if (s1) ok = check(cudaStreamDestroy(s1), "cudaStreamDestroy(dev1)") && ok;
  if (event) ok = check(cudaEventDestroy(event), "cudaEventDestroy") && ok;
  if (!ok) return 1;
  std::puts("streamOrderedAllocationP2P PASSED");
  return 0;
}
}

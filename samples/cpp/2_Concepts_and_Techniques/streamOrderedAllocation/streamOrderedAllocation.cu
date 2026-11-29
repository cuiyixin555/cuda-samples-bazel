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

#include "streamOrderedAllocation.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

namespace {
__global__ void add_vectors(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

bool check(cudaError_t e, const char* op) {
  if (e == cudaSuccess) return true;
  std::fprintf(stderr, "%s failed: %s\n", op, cudaGetErrorString(e));
  return false;
}
}  // namespace

namespace streamOrderedAllocation {
int run_demo(int nelem) {
  int count = 0, supported = 0;
  if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount") || count == 0)
    return 77;
  if (!check(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, 0),
             "cudaDeviceGetAttribute"))
    return 77;
  if (!supported) {
    std::puts("SKIP: device does not support memory pools (exit 77)");
    return 77;
  }
  std::vector<float> a(nelem), b(nelem), c(nelem);
  for (int i = 0; i < nelem; ++i) {
    a[i] = static_cast<float>(i & 255) / 255.f;
    b[i] = static_cast<float>((i * 3) & 255) / 255.f;
  }
  cudaStream_t stream;
  float *da = nullptr, *db = nullptr, *dc = nullptr;
  if (!check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags"))
    return 1;
  size_t bytes = static_cast<size_t>(nelem) * sizeof(float);
  if (!check(cudaMallocAsync(&da, bytes, stream), "cudaMallocAsync(a)") ||
      !check(cudaMallocAsync(&db, bytes, stream), "cudaMallocAsync(b)") ||
      !check(cudaMallocAsync(&dc, bytes, stream), "cudaMallocAsync(c)"))
    return 1;
  check(cudaMemcpyAsync(da, a.data(), bytes, cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync(a)");
  check(cudaMemcpyAsync(db, b.data(), bytes, cudaMemcpyHostToDevice, stream),
        "cudaMemcpyAsync(b)");
  add_vectors<<<(nelem + 255) / 256, 256, 0, stream>>>(da, db, dc, nelem);
  if (!check(cudaGetLastError(), "add_vectors"))
    return 1;
  check(cudaMemcpyAsync(c.data(), dc, bytes, cudaMemcpyDeviceToHost, stream),
        "cudaMemcpyAsync(c)");
  check(cudaFreeAsync(da, stream), "cudaFreeAsync(a)");
  check(cudaFreeAsync(db, stream), "cudaFreeAsync(b)");
  check(cudaFreeAsync(dc, stream), "cudaFreeAsync(c)");
  if (!check(cudaStreamSynchronize(stream), "cudaStreamSynchronize"))
    return 1;
  bool ok = true;
  for (int i = 0; i < nelem; ++i)
    if (c[i] != a[i] + b[i]) { ok = false; break; }
  cudaMemPool_t pool;
  if (check(cudaDeviceGetDefaultMemPool(&pool, 0), "cudaDeviceGetDefaultMemPool")) {
    uint64_t threshold = UINT64_MAX;
    check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold),
          "cudaMemPoolSetAttribute");
  }
  cudaStreamDestroy(stream);
  std::puts(ok ? "streamOrderedAllocation PASSED" : "streamOrderedAllocation FAILED");
  return ok ? 0 : 1;
}
}  // namespace streamOrderedAllocation

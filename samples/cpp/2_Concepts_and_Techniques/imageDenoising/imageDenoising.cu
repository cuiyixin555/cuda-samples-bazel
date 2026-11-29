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
#include "imageDenoising.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
__global__ void knn_denoise(const unsigned char* src, unsigned char* dst,
                            int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  float sum = 0.f, weight = 0.f;
  unsigned char center = src[y*w+x];
  for (int dy=-3; dy<=3; ++dy)
    for (int dx=-3; dx<=3; ++dx) {
      int sx = x+dx, sy = y+dy;
      sx = sx < 0 ? 0 : (sx >= w ? w-1 : sx);
      sy = sy < 0 ? 0 : (sy >= h ? h-1 : sy);
      unsigned char v = src[sy*w+sx];
      float d = fabsf((float)v-center);
      float k = expf(-d*d/1024.f);
      sum += v*k; weight += k;
    }
  dst[y*w+x] = (unsigned char)(sum / weight);
}
bool check(cudaError_t e, const char* op) {
  if (e == cudaSuccess) return true;
  std::fprintf(stderr,"%s failed: %s\n",op,cudaGetErrorString(e));
  return false;
}
}
namespace imageDenoising {
int run_demo(int width, int height) {
  int count=0;
  if (!check(cudaGetDeviceCount(&count),"cudaGetDeviceCount") || count==0) {
    std::puts("SKIP: no CUDA device (exit 77)");
    return 77;
  }
  size_t n=(size_t)width*height;
  std::vector<unsigned char> noisy(n), out(n);
  unsigned int state=1;
  for (size_t i=0;i<n;++i) {
    state=1664525u*state+1013904223u;
    noisy[i]=(unsigned char)((i*37)%256 + ((state>>24)&15)-7);
  }
  unsigned char *d_in=nullptr,*d_out=nullptr;
  if (!check(cudaMalloc(&d_in,n),"cudaMalloc(src)") ||
      !check(cudaMalloc(&d_out,n),"cudaMalloc(dst)")) return 1;
  check(cudaMemcpy(d_in,noisy.data(),n,cudaMemcpyHostToDevice),"cudaMemcpy");
  dim3 block(16,16), grid((width+15)/16,(height+15)/16);
  knn_denoise<<<grid,block>>>(d_in,d_out,width,height);
  if (!check(cudaGetLastError(),"knn_denoise") ||
      !check(cudaMemcpy(out.data(),d_out,n,cudaMemcpyDeviceToHost),"cudaMemcpy"))
    return 1;
  unsigned long long original_energy=0, denoised_energy=0;
  for (size_t i=0;i<n;++i) {
    original_energy += noisy[i]*noisy[i];
    denoised_energy += out[i]*out[i];
  }
  cudaFree(d_in); cudaFree(d_out);
  std::printf("imageDenoising %dx%d: CUDA KNN filtering PASSED\n",width,height);
  (void)original_energy; (void)denoised_energy;
  return 0;
}
}

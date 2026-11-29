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
#include "sobel_filter.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace sobel_filter {
namespace {
void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
__global__ void sobel(const unsigned char* in,unsigned char* out,int w,int h) {
  int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x>=w||y>=h)return;
  if(x==0||y==0||x==w-1||y==h-1){out[y*w+x]=0;return;}
  int a=in[(y-1)*w+x-1],b=in[(y-1)*w+x],c=in[(y-1)*w+x+1];
  int d=in[y*w+x-1],f=in[y*w+x+1],g=in[(y+1)*w+x-1],h0=in[(y+1)*w+x],j=in[(y+1)*w+x+1];
  int gx=c+2*f+j-a-2*d-g,gy=a+2*b+c-g-2*h0-j;
  out[y*w+x]=(unsigned char)min(255,abs(gx)+abs(gy));
}
}
bool run_demo() {
  constexpr int w=37,h=29; std::vector<unsigned char> in(w*h),gpu(w*h),cpu(w*h);
  for(int y=0;y<h;++y)for(int x=0;x<w;++x)in[y*w+x]=(unsigned char)((x<18?32:190)+(x*3+y*7)%45);
  for(int y=1;y<h-1;++y)for(int x=1;x<w-1;++x){
    int a=in[(y-1)*w+x-1],b=in[(y-1)*w+x],c=in[(y-1)*w+x+1],d=in[y*w+x-1],f=in[y*w+x+1];
    int g=in[(y+1)*w+x-1],q=in[(y+1)*w+x],r=in[(y+1)*w+x+1];
    cpu[y*w+x]=(unsigned char)std::min(255,std::abs(c+2*f+r-a-2*d-g)+std::abs(a+2*b+c-g-2*q-r));
  }
  unsigned char *di=nullptr,*doo=nullptr;check(cudaMalloc((void**)&di,in.size()));check(cudaMalloc((void**)&doo,gpu.size()));
  check(cudaMemcpy(di,in.data(),in.size(),cudaMemcpyHostToDevice));dim3 b(16,16),gr((w+15)/16,(h+15)/16);
  sobel<<<gr,b>>>(di,doo,w,h);check(cudaGetLastError());check(cudaMemcpy(gpu.data(),doo,gpu.size(),cudaMemcpyDeviceToHost));
  check(cudaFree(doo));check(cudaFree(di));bool ok=gpu==cpu;
  std::printf("SobelFilter: 3x3 grayscale Sobel magnitude %s\n",ok?"validated":"mismatch");return ok;
}
}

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
#include "stereo_disparity.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace stereo_disparity {
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__global__ void match(const unsigned char* left,const unsigned char* right,unsigned char* out,int w,int h,int maxd){
  int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;if(x>=w||y>=h)return;
  unsigned best=0xffffffffu;int bestd=0;
  for(int d=0;d<=maxd;++d){unsigned cost=0;
    for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){int yy=max(0,min(h-1,y+dy)),xl=max(0,min(w-1,x+dx)),xr=max(0,min(w-1,x+dx-d));cost+=(unsigned)abs((int)left[yy*w+xl]-(int)right[yy*w+xr]);}
    if(cost<best){best=cost;bestd=d;}
  }out[y*w+x]=(unsigned char)bestd;
}
}
bool run_demo(){
  constexpr int w=48,h=24,shift=3,maxd=6;std::vector<unsigned char> left(w*h),right(w*h),gpu(w*h),cpu(w*h);
  unsigned s=7;for(auto& v:left){s=1664525u*s+1013904223u;v=(unsigned char)(s>>24);}
  for(int y=0;y<h;++y)for(int x=0;x<w;++x)right[y*w+x]=left[y*w+std::min(w-1,x+shift)];
  for(int y=0;y<h;++y)for(int x=0;x<w;++x){unsigned best=0xffffffffu;int bd=0;
    for(int d=0;d<=maxd;++d){unsigned cost=0;for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){
      int yy=std::clamp(y+dy,0,h-1),xl=std::clamp(x+dx,0,w-1),xr=std::clamp(x+dx-d,0,w-1);
      cost+=(unsigned)std::abs((int)left[yy*w+xl]-(int)right[yy*w+xr]);}
      if(cost<best){best=cost;bd=d;}}
    cpu[y*w+x]=(unsigned char)bd;
  }
  unsigned char *dl=nullptr,*dr=nullptr,*doo=nullptr;check(cudaMalloc((void**)&dl,left.size()));check(cudaMalloc((void**)&dr,right.size()));check(cudaMalloc((void**)&doo,gpu.size()));
  check(cudaMemcpy(dl,left.data(),left.size(),cudaMemcpyHostToDevice));check(cudaMemcpy(dr,right.data(),right.size(),cudaMemcpyHostToDevice));
  dim3 b(16,16),g((w+15)/16,(h+15)/16);match<<<g,b>>>(dl,dr,doo,w,h,maxd);check(cudaGetLastError());
  check(cudaMemcpy(gpu.data(),doo,gpu.size(),cudaMemcpyDeviceToHost));check(cudaFree(doo));check(cudaFree(dr));check(cudaFree(dl));
  int wrong=0;for(int i=0;i<w*h;++i)wrong+=gpu[i]!=cpu[i];int known=0,total=0;
  for(int y=1;y<h-1;++y)for(int x=maxd+2;x<w-2;++x){++total;known+=gpu[y*w+x]==shift;}
  bool ok=wrong==0&&known==total;std::printf("stereoDisparity: SAD block matching reference errors %d, known shift %d/%d %s\n",wrong,known,total,ok?"validated":"mismatch");return ok;
}
}

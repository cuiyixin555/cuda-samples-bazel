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
#include "bicubic_texture.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace bicubic_texture {
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__device__ __host__ float weight(int i,float t){
  if(i==0)return (1-t)*(1-t)*(1-t)/6.f;
  if(i==1)return (3*t*t*t-6*t*t+4)/6.f;
  if(i==2)return (-3*t*t*t+3*t*t+3*t+1)/6.f;
  return t*t*t/6.f;
}
__device__ float sample(const float* in,int w,int h,float x,float y){
  int ix=(int)floorf(x),iy=(int)floorf(y);float fx=x-ix,fy=y-iy,v=0;
  for(int j=0;j<4;++j)for(int i=0;i<4;++i){
    int sx=max(0,min(w-1,ix+i-1)),sy=max(0,min(h-1,iy+j-1));
    v+=in[sy*w+sx]*weight(i,fx)*weight(j,fy);
  } return v;
}
__global__ void resize(const float* in,float* out,int sw,int sh,int dw,int dh){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=dw*dh)return;
  int x=i%dw,y=i/dw;float sx=(x+.5f)*sw/dw-.5f,sy=(y+.5f)*sh/dh-.5f;
  out[i]=sample(in,sw,sh,sx,sy);
}
}
bool run_demo(){
  constexpr int sw=13,sh=11,dw=19,dh=17;std::vector<float> in(sw*sh),gpu(dw*dh),cpu(dw*dh);
  for(int y=0;y<sh;++y)for(int x=0;x<sw;++x)in[y*sw+x]=std::sin(.31f*x)+std::cos(.27f*y)+.01f*x*y;
  for(int y=0;y<dh;++y)for(int x=0;x<dw;++x){
    float sx=(x+.5f)*sw/dw-.5f,sy=(y+.5f)*sh/dh-.5f;int ix=(int)std::floor(sx),iy=(int)std::floor(sy);
    float fx=sx-ix,fy=sy-iy,v=0;
    for(int j=0;j<4;++j)for(int i=0;i<4;++i){int xx=std::clamp(ix+i-1,0,sw-1),yy=std::clamp(iy+j-1,0,sh-1);v+=in[yy*sw+xx]*weight(i,fx)*weight(j,fy);}
    cpu[y*dw+x]=v;
  }
  float *di=nullptr,*doo=nullptr;check(cudaMalloc((void**)&di,in.size()*sizeof(float)));check(cudaMalloc((void**)&doo,gpu.size()*sizeof(float)));
  check(cudaMemcpy(di,in.data(),in.size()*sizeof(float),cudaMemcpyHostToDevice));resize<<<(dw*dh+127)/128,128>>>(di,doo,sw,sh,dw,dh);
  check(cudaGetLastError());check(cudaMemcpy(gpu.data(),doo,gpu.size()*sizeof(float),cudaMemcpyDeviceToHost));check(cudaFree(doo));check(cudaFree(di));
  float err=0;for(int i=0;i<dw*dh;++i)err=std::max(err,std::fabs(gpu[i]-cpu[i]));bool ok=err<2e-5f;
  std::printf("bicubicTexture: cubic B-spline resampling max error %.2g %s\n",err,ok?"validated":"mismatch");return ok;
}
}

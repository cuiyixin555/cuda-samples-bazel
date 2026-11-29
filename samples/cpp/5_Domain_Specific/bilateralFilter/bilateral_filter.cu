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
#include "bilateral_filter.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace bilateral_filter {
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__global__ void filter(const float* in,float* out,int w,int h,int radius,float ss,float sr){
  int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x>=w||y>=h)return;float center=in[y*w+x],sum=0,ws=0;
  for(int dy=-radius;dy<=radius;++dy)for(int dx=-radius;dx<=radius;++dx){
    int xx=max(0,min(w-1,x+dx)),yy=max(0,min(h-1,y+dy));float diff=in[yy*w+xx]-center;
    float q=expf(-(dx*dx+dy*dy)/(2*ss*ss)-diff*diff/(2*sr*sr));sum+=q*in[yy*w+xx];ws+=q;
  }out[y*w+x]=sum/ws;
}
}
bool run_demo(){
  constexpr int w=23,h=17,r=2;constexpr float ss=1.35f,sr=.16f;
  std::vector<float> in(w*h),gpu(w*h),cpu(w*h);
  for(int y=0;y<h;++y)for(int x=0;x<w;++x)in[y*w+x]=(x<w/2?.22f:.78f)+.04f*std::sin(.6f*x+.4f*y);
  for(int y=0;y<h;++y)for(int x=0;x<w;++x){
    float c=in[y*w+x],sum=0,ws=0;
    for(int dy=-r;dy<=r;++dy)for(int dx=-r;dx<=r;++dx){
      int xx=std::clamp(x+dx,0,w-1),yy=std::clamp(y+dy,0,h-1);float d=in[yy*w+xx]-c;
      float q=std::exp(-(dx*dx+dy*dy)/(2*ss*ss)-d*d/(2*sr*sr));sum+=q*in[yy*w+xx];ws+=q;
    }cpu[y*w+x]=sum/ws;
  }
  float *di=nullptr,*doo=nullptr;check(cudaMalloc((void**)&di,in.size()*sizeof(float)));check(cudaMalloc((void**)&doo,gpu.size()*sizeof(float)));
  check(cudaMemcpy(di,in.data(),in.size()*sizeof(float),cudaMemcpyHostToDevice));dim3 b(16,16),g((w+15)/16,(h+15)/16);
  filter<<<g,b>>>(di,doo,w,h,r,ss,sr);check(cudaGetLastError());check(cudaMemcpy(gpu.data(),doo,gpu.size()*sizeof(float),cudaMemcpyDeviceToHost));
  check(cudaFree(doo));check(cudaFree(di));float err=0;for(int i=0;i<w*h;++i)err=std::max(err,std::fabs(gpu[i]-cpu[i]));
  bool ok=err<2e-5f;std::printf("bilateralFilter: 5x5 edge-aware smoothing max error %.2g %s\n",err,ok?"validated":"mismatch");return ok;
}
}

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
#include "recursive_gaussian.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace recursive_gaussian {
namespace {
struct Coeff {float a0,a1,a2,a3,b1,b2,cp,cn;};
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
Coeff coefficients(float sigma){
  float alpha=1.695f/sigma,e=std::exp(-alpha),e2=e*e,b1=-2*e,b2=e2;
  float k=(1-e)*(1-e)/(1+2*alpha*e-e2),a0=k,a1=k*(alpha-1)*e,a2=k*(alpha+1)*e,a3=-k*e2;
  return {a0,a1,a2,a3,b1,b2,(a0+a1)/(1+b1+b2),(a2+a3)/(1+b1+b2)};
}
__device__ void recurse_line(const float* src,float* dst,int n,int stride,float a0,float a1,float a2,float a3,float b1,float b2,float cp,float cn){
  float xp=src[0],yb=cp*xp,yp=yb;
  for(int i=0;i<n;++i){float xc=src[i*stride],yc=a0*xc+a1*xp-b1*yp-b2*yb;dst[i*stride]=yc;xp=xc;yb=yp;yp=yc;}
  float xn=src[(n-1)*stride],xa=xn,yn=cn*xn,ya=yn;
  for(int i=n-1;i>=0;--i){float xc=src[i*stride],yc=a2*xn+a3*xa-b1*yn-b2*ya;dst[i*stride]+=yc;xa=xn;xn=xc;ya=yn;yn=yc;}
}
__global__ void lines(const float* src,float* dst,int w,int h,bool vertical,float a0,float a1,float a2,float a3,float b1,float b2,float cp,float cn){
  int line=blockIdx.x*blockDim.x+threadIdx.x, n=vertical?h:w, count=vertical?w:h;if(line>=count)return;
  int stride=vertical?w:1,base=vertical?line:line*w;
  recurse_line(src+base,dst+base,n,stride,a0,a1,a2,a3,b1,b2,cp,cn);
}
void cpu_line(const std::vector<float>& src,std::vector<float>& dst,int w,int h,bool vertical,const Coeff& c){
  int n=vertical?h:w,count=vertical?w:h,stride=vertical?w:1;
  for(int line=0;line<count;++line){int base=vertical?line:line*w;float xp=src[base],yb=c.cp*xp,yp=yb;
    for(int i=0;i<n;++i){int p=base+i*stride;float x=src[p],y=c.a0*x+c.a1*xp-c.b1*yp-c.b2*yb;dst[p]=y;xp=x;yb=yp;yp=y;}
    float xn=src[base+(n-1)*stride],xa=xn,yn=c.cn*xn,ya=yn;
    for(int i=n-1;i>=0;--i){int p=base+i*stride;float x=src[p],y=c.a2*xn+c.a3*xa-c.b1*yn-c.b2*ya;dst[p]+=y;xa=xn;xn=x;ya=yn;yn=y;}
  }
}
}
bool run_demo(){
  constexpr int w=27,h=19;constexpr float sigma=1.4f;std::vector<float> in(w*h),gpu(w*h),tmp(w*h),cpu(w*h),ctmp(w*h);
  for(int y=0;y<h;++y)for(int x=0;x<w;++x)in[y*w+x]=((x>8&&x<18&&y>5&&y<14)?1.f:0.f)+.08f*std::sin(.4f*x+.2f*y);
  Coeff c=coefficients(sigma);cpu_line(in,ctmp,w,h,false,c);cpu_line(ctmp,cpu,w,h,true,c);
  float *di=nullptr,*dt=nullptr,*doo=nullptr;check(cudaMalloc((void**)&di,in.size()*sizeof(float)));check(cudaMalloc((void**)&dt,in.size()*sizeof(float)));check(cudaMalloc((void**)&doo,in.size()*sizeof(float)));
  check(cudaMemcpy(di,in.data(),in.size()*sizeof(float),cudaMemcpyHostToDevice));
  lines<<<(h+63)/64,64>>>(di,dt,w,h,false,c.a0,c.a1,c.a2,c.a3,c.b1,c.b2,c.cp,c.cn);check(cudaGetLastError());
  lines<<<(w+63)/64,64>>>(dt,doo,w,h,true,c.a0,c.a1,c.a2,c.a3,c.b1,c.b2,c.cp,c.cn);check(cudaGetLastError());
  check(cudaMemcpy(gpu.data(),doo,gpu.size()*sizeof(float),cudaMemcpyDeviceToHost));check(cudaFree(doo));check(cudaFree(dt));check(cudaFree(di));
  float err=0;for(int i=0;i<w*h;++i)err=std::max(err,std::fabs(gpu[i]-cpu[i]));bool ok=err<3e-5f;
  std::printf("recursiveGaussian: separable Deriche recurrence max error %.2g %s\n",err,ok?"validated":"mismatch");return ok;
}
}

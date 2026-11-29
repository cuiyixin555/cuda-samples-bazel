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
#include "convolution_fft_2d.h"
#include <cuda_runtime.h>
#include <cufft.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace convolution_fft_2d {
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void check_fft(cufftResult e){if(e!=CUFFT_SUCCESS)throw std::runtime_error("CUFFT operation failed");}
__global__ void multiply_spectra(cufftComplex* a,const cufftComplex* b,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){cufftComplex x=a[i],y=b[i];a[i].x=x.x*y.x-x.y*y.y;a[i].y=x.x*y.y+x.y*y.x;}
}
}
bool run_demo(){
  constexpr int w=16,h=16,n=w*h,r=3;std::vector<float> input(n),kernel(n,0),cpu(n),gpu(n);
  for(int y=0;y<h;++y)for(int x=0;x<w;++x)input[y*w+x]=std::sin(.3f*x)+std::cos(.21f*y)+.01f*x*y;
  float ksum=0;for(int dy=-r;dy<=r;++dy)for(int dx=-r;dx<=r;++dx){float v=std::exp(-(dx*dx+dy*dy)/4.f);kernel[(dy+h)%h*w+(dx+w)%w]=v;ksum+=v;}
  for(float& v:kernel)v/=ksum;
  for(int y=0;y<h;++y)for(int x=0;x<w;++x){float s=0;for(int dy=-r;dy<=r;++dy)for(int dx=-r;dx<=r;++dx)s+=input[((y-dy+h)%h)*w+(x-dx+w)%w]*std::exp(-(dx*dx+dy*dy)/4.f)/ksum;cpu[y*w+x]=s;}
  std::vector<cufftComplex> host_a(n),host_b(n);
  for(int i=0;i<n;++i){host_a[i]={input[i],0};host_b[i]={kernel[i],0};}
  cufftComplex *a=nullptr,*b=nullptr;check(cudaMalloc((void**)&a,n*sizeof(cufftComplex)));check(cudaMalloc((void**)&b,n*sizeof(cufftComplex)));
  check(cudaMemcpy(a,host_a.data(),n*sizeof(cufftComplex),cudaMemcpyHostToDevice));check(cudaMemcpy(b,host_b.data(),n*sizeof(cufftComplex),cudaMemcpyHostToDevice));
  cufftHandle plan;check_fft(cufftPlan2d(&plan,h,w,CUFFT_C2C));check_fft(cufftExecC2C(plan,a,a,CUFFT_FORWARD));check_fft(cufftExecC2C(plan,b,b,CUFFT_FORWARD));
  multiply_spectra<<<(n+255)/256,256>>>(a,b,n);check(cudaGetLastError());check_fft(cufftExecC2C(plan,a,a,CUFFT_INVERSE));
  check(cudaMemcpy(host_a.data(),a,n*sizeof(cufftComplex),cudaMemcpyDeviceToHost));for(int i=0;i<n;++i)gpu[i]=host_a[i].x/n;
  check_fft(cufftDestroy(plan));check(cudaFree(b));check(cudaFree(a));
  float err=0;for(int i=0;i<n;++i)err=std::max(err,std::fabs(gpu[i]-cpu[i]));bool ok=err<2e-4f;
  std::printf("convolutionFFT2D: CUFFT circular convolution max error %.2g %s\n",err,ok?"validated":"mismatch");return ok;
}
}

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
#include "dwt_haar_1d.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace dwt_haar_1d {
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__global__ void haar_stage(const float* src,float* dst,int n,int len){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;constexpr float k=.7071067811865475f;
  if(i<len/2)dst[i]=(src[2*i]+src[2*i+1])*k;
  else if(i<len){int pair=i-len/2;dst[i]=(src[2*pair]-src[2*pair+1])*k;}
  else dst[i]=src[i];
}
}
bool run_demo(){
  constexpr int n=128,levels=5;std::vector<float> in(n),gpu(n),cpu(n);
  for(int i=0;i<n;++i)in[i]=std::sin(.17f*i)+.3f*std::cos(.47f*i)+.001f*i;
  cpu=in;for(int len=n;len>n>>levels;len/=2){std::vector<float> next=cpu;for(int i=0;i<len/2;++i){next[i]=(cpu[2*i]+cpu[2*i+1])*.7071067811865475f;next[len/2+i]=(cpu[2*i]-cpu[2*i+1])*.7071067811865475f;}cpu.swap(next);}
  float *a=nullptr,*b=nullptr;check(cudaMalloc((void**)&a,n*sizeof(float)));check(cudaMalloc((void**)&b,n*sizeof(float)));
  check(cudaMemcpy(a,in.data(),n*sizeof(float),cudaMemcpyHostToDevice));for(int len=n;len>n>>levels;len/=2){haar_stage<<<(n+127)/128,128>>>(a,b,n,len);check(cudaGetLastError());std::swap(a,b);}
  check(cudaMemcpy(gpu.data(),a,n*sizeof(float),cudaMemcpyDeviceToHost));check(cudaFree(b));check(cudaFree(a));
  float err=0;for(int i=0;i<n;++i)err=std::max(err,std::fabs(gpu[i]-cpu[i]));bool ok=err<2e-6f;
  std::printf("dwtHaar1D: %d-level Haar decomposition max error %.2g %s\n",levels,err,ok?"validated":"mismatch");return ok;
}
}

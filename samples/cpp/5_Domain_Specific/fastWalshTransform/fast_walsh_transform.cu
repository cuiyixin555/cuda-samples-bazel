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
#include "fast_walsh_transform.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace fast_walsh_transform {
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__global__ void butterfly(const float* src,float* dst,int n,int stride){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){if(i&stride)dst[i]=src[i-stride]-src[i];else dst[i]=src[i]+src[i+stride];}
}
}
bool run_demo(){
  constexpr int n=256;std::vector<float> in(n),gpu(n),cpu(n);
  for(int i=0;i<n;++i)in[i]=std::sin(.13f*i)+.1f*std::cos(.7f*i);
  for(int k=0;k<n;++k){float s=0;for(int j=0;j<n;++j){int parity=__builtin_popcount((unsigned)(k&j))&1;s+=(parity?-1.f:1.f)*in[j];}cpu[k]=s;}
  float *a=nullptr,*b=nullptr;check(cudaMalloc((void**)&a,n*sizeof(float)));check(cudaMalloc((void**)&b,n*sizeof(float)));check(cudaMemcpy(a,in.data(),n*sizeof(float),cudaMemcpyHostToDevice));
  for(int stride=1;stride<n;stride*=2){butterfly<<<(n+127)/128,128>>>(a,b,n,stride);check(cudaGetLastError());std::swap(a,b);}
  check(cudaMemcpy(gpu.data(),a,n*sizeof(float),cudaMemcpyDeviceToHost));check(cudaFree(b));check(cudaFree(a));
  float err=0;for(int i=0;i<n;++i)err=std::max(err,std::fabs(gpu[i]-cpu[i]));bool ok=err<3e-5f;
  std::printf("fastWalshTransform: 256-element Walsh-Hadamard transform max error %.2g %s\n",err,ok?"validated":"mismatch");return ok;
}
}

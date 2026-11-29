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
#include "MC_EstimatePiInlineQ.h"
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <vector>
namespace cg=cooperative_groups;
namespace mc_pi {
namespace {
__device__ float radical_inverse2(unsigned k){float r=0.f,p=.5f;while(k){if(k&1u)r+=p;p*=.5f;k>>=1;}return r;}
__device__ double radical_inverse2d(unsigned k){double r=0,p=.5;while(k){if(k&1u)r+=p;p*=.5;k>>=1;}return r;}
__device__ float radical_inverse3(unsigned k){float r=0.f,p=1.f/3.f;while(k){unsigned d=k%3;r+=d*p;p/=3.f;k/=3;}return r;}
__device__ double radical_inverse3d(unsigned k){double r=0,p=1.0/3.0;while(k){unsigned d=k%3;r+=d*p;p/=3.0;k/=3;}return r;}
template<typename T> __global__ void count_inline_q(unsigned* out,unsigned n){
  cg::thread_block cta=cg::this_thread_block();extern __shared__ unsigned shared[];unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;unsigned inside=0;
  for(unsigned i=tid;i<n;i+=gridDim.x*blockDim.x){T x,y;if(sizeof(T)==sizeof(float)){x=(T)radical_inverse2(i);y=(T)radical_inverse3(i);}else{x=(T)radical_inverse2d(i);y=(T)radical_inverse3d(i);}if(x*x+y*y<T(1))++inside;}
  shared[threadIdx.x]=inside;cg::sync(cta);for(unsigned s=blockDim.x/2;s>0;s>>=1){if(threadIdx.x<s){shared[threadIdx.x]+=shared[threadIdx.x+s];}cg::sync(cta);}if(threadIdx.x==0)out[blockIdx.x]=shared[0];
}
}
bool estimate_pi(unsigned n,bool double_precision,double* estimate){if(!estimate||n==0)return false;cudaSetDevice(0);cudaDeviceProp p{};if(cudaGetDeviceProperties(&p,0)!=cudaSuccess)return false;unsigned b=128,g=(n+b-1)/b;if(g>p.multiProcessorCount*20)g=p.multiProcessorCount*20;if(!g)g=1;unsigned* d=nullptr;if(cudaMalloc(&d,g*sizeof(unsigned))!=cudaSuccess)return false;if(double_precision)count_inline_q<double><<<g,b,b*sizeof(unsigned)>>>(d,n);else count_inline_q<float><<<g,b,b*sizeof(unsigned)>>>(d,n);if(cudaDeviceSynchronize()!=cudaSuccess){cudaFree(d);return false;}std::vector<unsigned>h(g);if(cudaMemcpy(h.data(),d,g*sizeof(unsigned),cudaMemcpyDeviceToHost)!=cudaSuccess){cudaFree(d);return false;}cudaFree(d);unsigned inside=0;for(unsigned v:h)inside+=v;*estimate=4.0*(double)inside/(double)n;return true;}
}

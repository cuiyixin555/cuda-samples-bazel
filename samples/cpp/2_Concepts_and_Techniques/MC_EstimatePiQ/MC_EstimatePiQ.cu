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

#include "MC_EstimatePiQ.h"
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <curand.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <numeric>
namespace cg=cooperative_groups;
namespace mc_pi {
namespace {
template<typename T> __global__ void count_batch(unsigned* out,const T* points,unsigned n){
  cg::thread_block cta=cg::this_thread_block();extern __shared__ unsigned shared[];unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;unsigned inside=0;for(unsigned i=tid;i<n;i+=gridDim.x*blockDim.x){T x=points[i];T y=points[n+i];if(x*x+y*y<T(1))++inside;}shared[threadIdx.x]=inside;cg::sync(cta);for(unsigned s2=blockDim.x/2;s2>0;s2>>=1){if(threadIdx.x<s2){shared[threadIdx.x]+=shared[threadIdx.x+s2];cg::sync(cta);}}if(threadIdx.x==0)out[blockIdx.x]=shared[0];}
template<typename T> bool run_impl(unsigned n,bool,double*) ;
} // namespace

bool estimate_pi(unsigned int num_sims,bool double_precision,double* estimate){
  if(!estimate||num_sims==0)return false;
  cudaSetDevice(0);cudaDeviceProp prop{};if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess)return false;
  constexpr unsigned b=128;unsigned g=(num_sims+b-1)/b;if(g>prop.multiProcessorCount*20)g=prop.multiProcessorCount*20;if(g==0)g=1;
  void* points=nullptr;unsigned* partial=nullptr;if(cudaMalloc(&points,2*(size_t)num_sims*(double_precision?sizeof(double):sizeof(float)))!=cudaSuccess)return false;if(cudaMalloc(&partial,g*sizeof(unsigned))!=cudaSuccess){cudaFree(points);return false;}curandGenerator_t gen;curandRngType rng=CURAND_RNG_QUASI_SOBOL64;curandStatus_t cs=curandCreateGenerator(&gen,rng);  if(cs!=CURAND_STATUS_SUCCESS)return false;if(curandSetQuasiRandomGeneratorDimensions(gen,2)!=CURAND_STATUS_SUCCESS)return false;  if(double_precision)cs=curandGenerateUniformDouble(gen,(double*)points,2*num_sims);else cs=curandGenerateUniform(gen,(float*)points,2*num_sims);if(cs!=CURAND_STATUS_SUCCESS){curandDestroyGenerator(gen);cudaFree(points);cudaFree(partial);return false;}curandDestroyGenerator(gen);unsigned inside=0;if(double_precision){count_batch<double><<<g,b,b*sizeof(unsigned)>>>(partial,(const double*)points,num_sims);}else{count_batch<float><<<g,b,b*sizeof(unsigned)>>>(partial,(const float*)points,num_sims);}if(cudaDeviceSynchronize()!=cudaSuccess){cudaFree(points);cudaFree(partial);return false;}std::vector<unsigned> host(g);if(cudaMemcpy(host.data(),partial,g*sizeof(unsigned),cudaMemcpyDeviceToHost)!=cudaSuccess)return false;for(unsigned v:host)inside+=v;cudaFree(points);cudaFree(partial);
  *estimate=4.0*(double)inside/(double)num_sims;return true;
}
} // namespace mc_pi

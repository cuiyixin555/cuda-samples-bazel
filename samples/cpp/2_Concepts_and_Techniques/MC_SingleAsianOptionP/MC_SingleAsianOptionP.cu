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

#include "MC_SingleAsianOptionP.h"
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cooperative_groups.h>
#include <cmath>
#include <vector>
namespace cg=cooperative_groups;
namespace mc_asian {
__global__ void init_rng(curandState* s,unsigned seed){unsigned i=blockIdx.x*blockDim.x+threadIdx.x;curand_init(seed,i,0,&s[i]);}
__global__ void price(float* out,curandState* states,unsigned n,unsigned steps,float spot,float strike,float r,float sigma,float dt){
 extern __shared__ float sums[];unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;curandState st=states[tid];float sum=0.f;for(unsigned i=tid;i<n;i+=gridDim.x*blockDim.x){float s=1.f,avg=0.f;float drift=(r-.5f*sigma*sigma)*dt,diff=sigma*sqrtf(dt);for(unsigned t=0;t<steps;++t){s*=expf(drift+diff*curand_normal(&st));avg+=s;}avg=avg*spot/(float)steps;sum+=fmaxf(avg-strike,0.f);}sums[threadIdx.x]=sum;cg::thread_block cta=cg::this_thread_block();cg::sync(cta);for(unsigned k=blockDim.x/2;k;k>>=1){if(threadIdx.x<k)sums[threadIdx.x]+=sums[threadIdx.x+k];cg::sync(cta);}if(threadIdx.x==0)out[blockIdx.x]=sums[0];}
bool run_demo(unsigned n,unsigned seed,double* value){cudaSetDevice(0);cudaDeviceProp p{};if(cudaGetDeviceProperties(&p,0)!=cudaSuccess)return false;unsigned b=128,g=(n+b-1)/b;if(g>p.multiProcessorCount*20)g=p.multiProcessorCount*20;if(!g)return false;curandState* states=nullptr;float* partial=nullptr;if(cudaMalloc(&states,(size_t)g*b*sizeof(curandState))!=cudaSuccess)return false;if(cudaMalloc(&partial,g*sizeof(float))!=cudaSuccess){cudaFree(states);return false;}init_rng<<<g,b>>>(states,seed);if(cudaGetLastError()!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess)return false;Option o{40,35,.03,.20,1.0/3.0,1.0/261.0};unsigned steps=(unsigned)(o.tenor/o.dt);price<<<g,b,b*sizeof(float)>>>(partial,states,n,steps,(float)o.spot,(float)o.strike,(float)o.r,(float)o.sigma,(float)o.dt);if(cudaGetLastError()!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess)return false;std::vector<float> host(g);if(cudaMemcpy(host.data(),partial,g*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess)return false;double sum=0;for(float v:host)sum+=v;*value=(sum/n)*exp(-o.r*o.tenor);cudaFree(states);cudaFree(partial);return true;} }

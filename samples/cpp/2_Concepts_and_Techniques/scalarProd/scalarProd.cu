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

#include "scalarProd.h"
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <vector>
#include <cmath>
#include <cstdio>
namespace cg=cooperative_groups;
__global__ void scalar_kernel(float* out,const float* a,const float* b,int vectors,int elements){extern __shared__ float acc[];for(int v=blockIdx.x;v<vectors;v+=gridDim.x){int base=v*elements;for(int i=threadIdx.x;i<1024;i+=blockDim.x){float sum=0;for(int p=base+i;p<base+elements;p+=1024)sum+=a[p]*b[p];acc[i]=sum;}cg::thread_block cta=cg::this_thread_block();cg::sync(cta);for(int s=512;s>0;s>>=1){for(int i=threadIdx.x;i<s;i+=blockDim.x)acc[i]+=acc[i+s];cg::sync(cta);}if(threadIdx.x==0)out[v]=acc[0];}}
bool run_scalar_prod_demo(){const int vn=256,en=4096;std::vector<float>a(vn*en),b(vn*en),gpu(vn),cpu(vn);srand(123);for(size_t i=0;i<a.size();++i){a[i]=(float)rand()/RAND_MAX;b[i]=(float)rand()/RAND_MAX;}for(int v=0;v<vn;++v){double s=0;for(int i=0;i<en;++i)s+=(double)a[v*en+i]*b[v*en+i];cpu[v]=(float)s;}float *da,*db,*dc;if(cudaMalloc(&da,a.size()*4)||cudaMalloc(&db,b.size()*4)||cudaMalloc(&dc,vn*4))return false;cudaMemcpy(da,a.data(),a.size()*4,cudaMemcpyHostToDevice);cudaMemcpy(db,b.data(),b.size()*4,cudaMemcpyHostToDevice);scalar_kernel<<<128,256,1024*sizeof(float)>>>(dc,da,db,vn,en);if(cudaDeviceSynchronize()!=cudaSuccess)return false;cudaMemcpy(gpu.data(),dc,vn*4,cudaMemcpyDeviceToHost);cudaFree(da);cudaFree(db);cudaFree(dc);double num=0,den=0;for(int i=0;i<vn;++i){num+=std::abs(gpu[i]-cpu[i]);den+=std::abs(cpu[i]);}std::printf("L1 relative error: %.6e\n", num/den); return num/den<1e-4;}

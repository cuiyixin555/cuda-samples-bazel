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

#include "inlinePTX.h"
#include <cuda_runtime.h>
#include <vector>
#include <cstdio>
__global__ void sequence_gpu(int* out,int n){unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<(unsigned)n){unsigned lane;asm("mov.u32 %0, %%laneid;" : "=r"(lane));out[i]=(int)lane;}}
bool run_inline_ptx_demo(){int n=1000;int* d=nullptr;if(cudaMalloc(&d,n*sizeof(int))!=cudaSuccess)return false;sequence_gpu<<<4,256>>>(d,n);if(cudaDeviceSynchronize()!=cudaSuccess)return false;std::vector<int> h(n);if(cudaMemcpy(h.data(),d,n*sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess){cudaFree(d);return false;}cudaFree(d);for(int i=0;i<n;++i)if(h[i]!=i%32)return false;return true;}

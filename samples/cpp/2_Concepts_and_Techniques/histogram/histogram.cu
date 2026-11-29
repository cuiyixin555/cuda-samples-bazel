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
#include "histogram.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
namespace histogram_demo {
__global__ void histogram_kernel(unsigned int *hist,const unsigned char *data,unsigned int n,int shift){
  unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n)atomicAdd(&hist[((unsigned)data[i])>>shift],1);
}
bool run_demo(){
  const unsigned n=1<<20;std::vector<unsigned char> data(n);for(unsigned i=0;i<n;++i)data[i]=(unsigned char)((i*197+i/256)%256);
  unsigned char *dd;unsigned int *dh64,*dh256,*h64,*h256;cudaMalloc(&dd,n);cudaMalloc(&dh64,64*sizeof(unsigned int));cudaMalloc(&dh256,256*sizeof(unsigned int));
  h64=(unsigned int*)calloc(64,sizeof(unsigned int));h256=(unsigned int*)calloc(256,sizeof(unsigned int));
  cudaMemcpy(dd,data.data(),n,cudaMemcpyHostToDevice);  unsigned int b=(n+255)/256,t=256;
  cudaMemset(dh64,0,64*sizeof(unsigned int));histogram_kernel<<<b,t>>>(dh64,dd,n,2);cudaDeviceSynchronize();
  cudaMemset(dh256,0,256*sizeof(unsigned int));histogram_kernel<<<b,t>>>(dh256,dd,n,0);cudaDeviceSynchronize();
  std::vector<unsigned int> g64(64),g256(256);cudaMemcpy(g64.data(),dh64,64*sizeof(unsigned int),cudaMemcpyDeviceToHost);cudaMemcpy(g256.data(),dh256,256*sizeof(unsigned int),cudaMemcpyDeviceToHost);
  bool ok=true;for(unsigned v:data)++h256[v];for(int i=0;i<64;++i){unsigned s=0;for(int j=i*4;j<i*4+4;++j)s+=h256[j];h64[i]=s;if(g64[i]!=h64[i])ok=false;}for(int i=0;i<256;++i)if(g256[i]!=h256[i])ok=false;
  cudaFree(dh256);cudaFree(dh64);cudaFree(dd);free(h256);free(h64);std::printf("histogram: 64-bin and 256-bin CUDA histograms validated\n");return ok;
}
}

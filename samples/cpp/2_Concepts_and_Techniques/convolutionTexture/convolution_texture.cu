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
#include "convolution_texture.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace convolution_texture {
__constant__ float ck[17];
__global__ void row_tex(float *dst,cudaTextureObject_t tex,int w,int h){
  int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;if(x>=w||y>=h)return;
  float s=0;for(int k=-8;k<=8;++k){int xx=x+k;xx=xx<0?0:(xx>=w?w-1:xx);s+=ck[k+8]*tex2D<float>(tex,xx+0.5f,y+0.5f);}dst[y*w+x]=s;
}
__global__ void col_tex(float *dst,cudaTextureObject_t tex,int w,int h){
  int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;if(x>=w||y>=h)return;
  float s=0;for(int k=-8;k<=8;++k){int yy=y+k;yy=yy<0?0:(yy>=h?h-1:yy);s+=ck[k+8]*tex2D<float>(tex,x+0.5f,yy+0.5f);}dst[y*w+x]=s;
}
bool run_demo(){
  const int w=256,h=256;float kernel[17];for(int i=0;i<17;++i)kernel[i]=(i%5)+1.0f;
  std::vector<float> src(w*h),buf(w*h),gpu(w*h),cpu(w*h);
  for(int i=0;i<(int)src.size();++i)src[i]=(float)((i*37)%19);
  cudaChannelFormatDesc ch=cudaCreateChannelDesc<float>();cudaArray *a,*ab;cudaMallocArray(&a,&ch,w,h);cudaMallocArray(&ab,&ch,w,h);
  cudaMemcpy2DToArray(a,0,0,src.data(),w*sizeof(float),w*sizeof(float),h,cudaMemcpyHostToDevice);
  cudaResourceDesc rd={};rd.resType=cudaResourceTypeArray;rd.res.array.array=a;
  cudaTextureDesc td={};td.addressMode[0]=cudaAddressModeClamp;td.addressMode[1]=cudaAddressModeClamp;td.filterMode=cudaFilterModePoint;td.readMode=cudaReadModeElementType;
  cudaTextureObject_t tex=0;cudaCreateTextureObject(&tex,&rd,&td,nullptr);
  cudaMemcpyToSymbol(ck,kernel,sizeof(kernel));float *dbuf,*dgpu;cudaMalloc(&dbuf,src.size()*sizeof(float));cudaMalloc(&dgpu,gpu.size()*sizeof(float));
  dim3 b(16,16),g((w+b.x-1)/b.x,(h+b.y-1)/b.y);
  row_tex<<<g,b>>>(dbuf,tex,w,h);cudaDeviceSynchronize();
  cudaResourceDesc rd2={};rd2.resType=cudaResourceTypeArray;rd2.res.array.array=ab;
  // Copy the row result through host memory into a 2-D CUDA array for the column pass.
  cudaMemcpy(buf.data(),dbuf,buf.size()*sizeof(float),cudaMemcpyDeviceToHost);
  cudaMemcpy2DToArray(ab,0,0,buf.data(),w*sizeof(float),w*sizeof(float),h,cudaMemcpyHostToDevice);
  cudaTextureObject_t tex2=0;cudaCreateTextureObject(&tex2,&rd2,&td,nullptr);col_tex<<<g,b>>>(dgpu,tex2,w,h);
  cudaMemcpy(gpu.data(),dgpu,gpu.size()*sizeof(float),cudaMemcpyDeviceToHost);
  for(int y=0;y<h;++y)for(int x=0;x<w;++x){
    float br=0;for(int k=-8;k<=8;++k){int xx=x+k;xx=xx<0?0:(xx>=w?w-1:xx);br+=kernel[k+8]*src[y*w+xx];}buf[y*w+x]=br;
  }
  for(int y=0;y<h;++y)for(int x=0;x<w;++x){float s=0;for(int k=-8;k<=8;++k){int yy=y+k;yy=yy<0?0:(yy>=h?h-1:yy);s+=kernel[k+8]*buf[yy*w+x];}cpu[y*w+x]=s;}
  double dl=0,sum=0;for(int i=0;i<(int)gpu.size();++i){double d=gpu[i]-cpu[i];dl+=d*d;sum+=cpu[i]*cpu[i];}double rel=std::sqrt(dl/sum);
  cudaDestroyTextureObject(tex2);cudaDestroyTextureObject(tex);cudaFree(dgpu);cudaFree(dbuf);cudaFreeArray(ab);cudaFreeArray(a);
  bool ok=rel<1e-5;std::printf("convolutionTexture: relative L2 = %.3e\n",rel);return ok;
}
}

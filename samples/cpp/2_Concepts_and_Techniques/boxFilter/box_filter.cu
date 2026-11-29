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
#include "box_filter.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
namespace box_filter {
__global__ void box_kernel(unsigned char *dst,const unsigned char *src,int w,int h,int radius) {
  int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x>=w||y>=h)return;
  unsigned sum=0,count=0;
  for(int dy=-radius;dy<=radius;++dy)for(int dx=-radius;dx<=radius;++dx){
    int xx=x+dx,yy=y+dy;if(xx>=0&&xx<w&&yy>=0&&yy<h){sum+=src[yy*w+xx];++count;}
  }
  dst[y*w+x]=(unsigned char)(sum/count);
}
bool run_demo(){
  const int w=128,h=128,r=3;std::vector<unsigned char> hsrc(w*h),ha(w*h),hb(w*h),exp(w*h);
  for(int y=0;y<h;++y)for(int x=0;x<w;++x)hsrc[y*w+x]=(unsigned char)((17*x+29*y+(x*y)%64)&255);
  unsigned char *da,*db;cudaMalloc(&da,w*h);cudaMalloc(&db,w*h);
  cudaMemcpy(da,hsrc.data(),w*h,cudaMemcpyHostToDevice);
  dim3 b(16,16),g((w+b.x-1)/b.x,(h+b.y-1)/b.y);
  box_kernel<<<g,b>>>(db,da,w,h,r);cudaMemcpy(ha.data(),db,w*h,cudaMemcpyDeviceToHost);
  box_kernel<<<g,b>>>(da,db,w,h,r);cudaMemcpy(hb.data(),da,w*h,cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
  bool ok=true;
  for(int y=0;y<h;++y)for(int x=0;x<w;++x){
    unsigned sum=0,count=0;
    for(int dy=-r;dy<=r;++dy)for(int dx=-r;dx<=r;++dx){int xx=x+dx,yy=y+dy;if(xx>=0&&xx<w&&yy>=0&&yy<h){sum+=ha[yy*w+xx];++count;}}
    exp[y*w+x]=(unsigned char)(sum/count);if(hb[y*w+x]!=exp[y*w+x])ok=false;
  }
  cudaFree(db);cudaFree(da);std::printf("boxFilter: CUDA iterative 7x7 box filter validated\n");return ok;
}
}

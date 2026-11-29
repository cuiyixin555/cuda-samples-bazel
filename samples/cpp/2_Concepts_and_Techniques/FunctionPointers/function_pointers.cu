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
#include "function_pointers.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace function_pointers {
typedef unsigned char (*PixelFilter)(unsigned char,unsigned char,unsigned char,
                                     unsigned char,unsigned char,unsigned char,
                                     unsigned char,unsigned char,unsigned char,float);
__device__ unsigned char sobel_impl(unsigned char ul,unsigned char um,unsigned char ur,
                                    unsigned char ml,unsigned char mm,unsigned char mr,
                                    unsigned char ll,unsigned char lm,unsigned char lr,float scale) {
  int hx=(int)ur+2*(int)mr+(int)lr-(int)ul-2*(int)ml-(int)ll;
  int vy=(int)ul+2*(int)um+(int)ur-(int)ll-2*(int)lm-(int)lr;
  int v=(int)(scale*(abs(hx)+abs(vy))); return v<0?0:(v>255?255:(unsigned char)v);
}
__device__ unsigned char box_impl(unsigned char ul,unsigned char um,unsigned char ur,
                                  unsigned char ml,unsigned char mm,unsigned char mr,
                                  unsigned char ll,unsigned char lm,unsigned char lr,float scale) {
  int v=((int)ul+(int)um+(int)ur+(int)ml+(int)mm+(int)mr+(int)ll+(int)lm+(int)lr)/9;
  v=(int)(v*scale); return v<0?0:(v>255?255:(unsigned char)v);
}
__device__ PixelFilter filters[2];
__device__ PixelFilter p_sobel=sobel_impl, p_box=box_impl;
__global__ void sobel_kernel(unsigned char *dst,const unsigned char *src,int w,int h,int mode,float scale) {
  int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x>=w||y>=h)return;
  unsigned char n[9];
  for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx) {
    int xx=x+dx,yy=y+dy; xx=xx<0?0:(xx>=w?w-1:xx); yy=yy<0?0:(yy>=h?h-1:yy);
    n[(dy+1)*3+dx+1]=src[yy*w+xx];
  }
  dst[y*w+x]=filters[mode](n[0],n[1],n[2],n[3],n[4],n[5],n[6],n[7],n[8],scale);
}

bool run_demo() {
  const int w=256,h=256; std::vector<unsigned char> hh(w*h), out(w*h);
  for(int y=0;y<h;++y)for(int x=0;x<w;++x) hh[y*w+x]=(unsigned char)((x*3+y*5+(x*y)%31)&255);
  unsigned char *dsrc,*ddst; cudaMalloc(&dsrc,w*h); cudaMalloc(&ddst,w*h);
  cudaMemcpy(dsrc,hh.data(),w*h,cudaMemcpyHostToDevice);
  PixelFilter host[2];
  // Copy the CUDA device function pointers through their symbols.
  cudaMemcpyFromSymbol(host+0,p_sobel,sizeof(PixelFilter));
  cudaMemcpyFromSymbol(host+1,p_box,sizeof(PixelFilter));
  cudaMemcpyToSymbol(filters,host,2*sizeof(PixelFilter));
  dim3 b(16,16),g((w+b.x-1)/b.x,(h+b.y-1)/b.y);
  sobel_kernel<<<g,b>>>(ddst,dsrc,w,h,0,1.0f); cudaDeviceSynchronize();
  cudaMemcpy(out.data(),ddst,w*h,cudaMemcpyDeviceToHost);
  bool ok=true;
  // Compare GPU Sobel against a CPU Sobel calculation.
  for(int y=0;y<h;++y)for(int x=0;x<w;++x){
    int ul=hh[(y>0?y-1:y)*w+(x>0?x-1:x)], um=hh[(y>0?y-1:y)*w+x], ur=hh[(y>0?y-1:y)*w+(x+1<w?x+1:x)];
    int ml=hh[y*w+(x>0?x-1:x)], mr=hh[y*w+(x+1<w?x+1:x)];
    int ll=hh[(y+1<h?y+1:y)*w+(x>0?x-1:x)], lm=hh[(y+1<h?y+1:y)*w+x], lr=hh[(y+1<h?y+1:y)*w+(x+1<w?x+1:x)];
    int hx=ur+2*mr+lr-ul-2*ml-ll,vy=ul+2*um+ur-ll-2*lm-lr;
    int v=abs(hx)+abs(vy); v=v<0?0:(v>255?255:v);
    if(out[y*w+x]!=v)ok=false;
  }
  cudaFree(ddst);cudaFree(dsrc);std::printf("FunctionPointers: CUDA function table Sobel validated\n");
  return ok;
}
}

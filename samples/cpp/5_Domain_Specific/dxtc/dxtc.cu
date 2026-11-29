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
#include "dxtc.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace dxtc {
namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
__device__ unsigned short rgb565(int r,int g,int b){return (unsigned short)(((r*31+127)/255<<11)|((g*63+127)/255<<5)|((b*31+127)/255));}
__device__ void color(unsigned short c,int* p){p[0]=((c>>11)&31)*255/31;p[1]=((c>>5)&63)*255/63;p[2]=(c&31)*255/31;}
__global__ void encode(const unsigned char* image,unsigned char* output,int w,int h){
  int block=blockIdx.x*blockDim.x+threadIdx.x, count=(w/4)*(h/4);if(block>=count)return;
  int p[16][3],lo[3]={255,255,255},hi[3]={0,0,0};
  for(int i=0;i<16;++i){int x=(block%(w/4))*4+i%4,y=(block/(w/4))*4+i/4,at=(y*w+x)*3;
    for(int c=0;c<3;++c){p[i][c]=image[at+c];lo[c]=min(lo[c],p[i][c]);hi[c]=max(hi[c],p[i][c]);}}
  unsigned short a=rgb565(hi[0],hi[1],hi[2]),b=rgb565(lo[0],lo[1],lo[2]);if(a<b){unsigned short t=a;a=b;b=t;}if(a==b){if(a>0)--b;else ++a;}
  int c0[3],c1[3],pal[4][3];color(a,c0);color(b,c1);
  for(int c=0;c<3;++c){pal[0][c]=c0[c];pal[1][c]=c1[c];pal[2][c]=(2*c0[c]+c1[c])/3;pal[3][c]=(c0[c]+2*c1[c])/3;}
  unsigned int indices=0;
  for(int i=0;i<16;++i){int best=0,be=0x7fffffff;for(int q=0;q<4;++q){int e=0;for(int c=0;c<3;++c){int d=p[i][c]-pal[q][c];e+=d*d;}if(e<be){be=e;best=q;}}
    indices|=(unsigned int)best<<(2*i);}
  unsigned char* dst=output+block*8;dst[0]=(unsigned char)a;dst[1]=(unsigned char)(a>>8);dst[2]=(unsigned char)b;dst[3]=(unsigned char)(b>>8);
  for(int j=0;j<4;++j)dst[4+j]=(unsigned char)(indices>>(8*j));
}
unsigned short pack565(int r,int g,int b){return (unsigned short)(((r*31+127)/255<<11)|((g*63+127)/255<<5)|((b*31+127)/255));}
void unpack(unsigned short c,int* p){p[0]=((c>>11)&31)*255/31;p[1]=((c>>5)&63)*255/63;p[2]=(c&31)*255/31;}
void cpu_encode(const std::vector<unsigned char>& image,std::vector<unsigned char>& out,int w,int h){
  for(int by=0;by<h/4;++by)for(int bx=0;bx<w/4;++bx){int p[16][3],lo[3]={255,255,255},hi[3]={0,0,0};
    for(int i=0;i<16;++i){int at=((by*4+i/4)*w+bx*4+i%4)*3;for(int c=0;c<3;++c){p[i][c]=image[at+c];lo[c]=std::min(lo[c],p[i][c]);hi[c]=std::max(hi[c],p[i][c]);}}
    unsigned short a=pack565(hi[0],hi[1],hi[2]),b=pack565(lo[0],lo[1],lo[2]);if(a<b)std::swap(a,b);if(a==b){if(a>0)--b;else ++a;}
    int c0[3],c1[3],pal[4][3];unpack(a,c0);unpack(b,c1);for(int c=0;c<3;++c){pal[0][c]=c0[c];pal[1][c]=c1[c];pal[2][c]=(2*c0[c]+c1[c])/3;pal[3][c]=(c0[c]+2*c1[c])/3;}
    unsigned int bits=0;for(int i=0;i<16;++i){int best=0,be=0x7fffffff;for(int q=0;q<4;++q){int e=0;for(int c=0;c<3;++c){int d=p[i][c]-pal[q][c];e+=d*d;}if(e<be){be=e;best=q;}}bits|=(unsigned int)best<<(2*i);}
    int block=by*(w/4)+bx;out[block*8]=a&255;out[block*8+1]=a>>8;out[block*8+2]=b&255;out[block*8+3]=b>>8;std::memcpy(out.data()+block*8+4,&bits,4);
  }
}
}
bool run_demo(){
  constexpr int w=16,h=12;std::vector<unsigned char> image(w*h*3),gpu((w/4)*(h/4)*8),cpu(gpu.size());
  for(int y=0;y<h;++y)for(int x=0;x<w;++x){int i=(y*w+x)*3;image[i]=(x*19+y*3)%256;image[i+1]=(x*7+y*23)%256;image[i+2]=(x*13+y*11)%256;}
  cpu_encode(image,cpu,w,h);unsigned char *di=nullptr,*doo=nullptr;
  check(cudaMalloc((void**)&di,image.size()));check(cudaMalloc((void**)&doo,gpu.size()));check(cudaMemcpy(di,image.data(),image.size(),cudaMemcpyHostToDevice));
  int blocks=(w/4)*(h/4);encode<<<(blocks+31)/32,32>>>(di,doo,w,h);check(cudaGetLastError());check(cudaMemcpy(gpu.data(),doo,gpu.size(),cudaMemcpyDeviceToHost));
  check(cudaFree(doo));check(cudaFree(di));bool ok=gpu==cpu;std::printf("dxtc: compact DXT1 RGB block compressor %s\n",ok?"validated":"mismatch");return ok;
}
}

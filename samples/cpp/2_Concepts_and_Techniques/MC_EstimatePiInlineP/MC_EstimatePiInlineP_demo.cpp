// MIT License
//
// Copyright (c) 2026 CUI Xin
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "MC_EstimatePiInlineP.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
int main(int argc,char** argv){
  unsigned n=100000;bool double_precision=false;
  for(int i=1;i<argc;++i){
    if(!std::strncmp(argv[i],"--sims=",7))n=(unsigned)std::strtoul(argv[i]+7,nullptr,10);
    else if(!std::strcmp(argv[i],"--precision=double")||!std::strcmp(argv[i],"--double"))double_precision=true;
  }
  double pi=0;if(!mc_pi::estimate_pi(n,double_precision,&pi)){std::puts("Test FAILED");return EXIT_FAILURE;}
  std::printf("Estimated pi: %.10f\n",pi);
  double error=std::abs(pi-3.141592653589793);
  std::printf("Relative error: %.6f\n",error/3.141592653589793);
  bool pass=error/3.141592653589793<0.01;std::puts(pass?"Test PASSED":"Test FAILED");return pass?EXIT_SUCCESS:EXIT_FAILURE;
}

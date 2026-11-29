#!/usr/bin/env bash
# MIT License
#
# Copyright (c) 2026 CUI Xin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

set -euo pipefail
fail() { echo "cudaNvSciNvMedia: $*" >&2; exit 1; }
[[ $# == 2 ]] || fail "expected demo source and output paths"
src=$(dirname "$1")
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail "upstream supports only x86_64 Linux to aarch64 cross-builds"
[[ -n ${TARGET_SYSROOT:-} && -d $TARGET_SYSROOT ]] || fail "set TARGET_SYSROOT to the SDK's aarch64 target sysroot"
[[ -n ${CROSS_CXX:-} ]] || fail "set CROSS_CXX to the SDK's aarch64-linux-gnu-g++"
[[ $("$CROSS_CXX" -dumpmachine) == aarch64*-linux-* ]] || fail "CROSS_CXX must target aarch64 Linux"
[[ -n ${CUDA_HOME:-} && -x $CUDA_HOME/bin/nvcc ]] || fail "set CUDA_HOME to a CUDA toolkit containing bin/nvcc"
[[ -d $CUDA_HOME/targets/aarch64-linux ]] || fail "CUDA_HOME needs the aarch64-linux CUDA target package"
[[ -n ${CUDA_SM:-} && $CUDA_SM =~ ^[0-9]+$ ]] || fail "set CUDA_SM to the target GPU SM (e.g. 72)"
[[ -n ${NVSCI_INCLUDE_DIR:-} && -f $NVSCI_INCLUDE_DIR/nvscibuf.h && -f $NVSCI_INCLUDE_DIR/nvscisync.h ]] || fail "set NVSCI_INCLUDE_DIR to matching target NvSci headers"
[[ -n ${NVSCI_LIB_DIR:-} && -f $NVSCI_LIB_DIR/libnvscibuf.so && -f $NVSCI_LIB_DIR/libnvscisync.so ]] || fail "set NVSCI_LIB_DIR to matching target NvSci libraries"
[[ -n ${NVMEDIA_INCLUDE_DIR:-} ]] || fail "set NVMEDIA_INCLUDE_DIR to the legacy NvMedia SDK headers"
for header in nvmedia_core.h nvmedia_common.h nvmedia_surface.h nvmedia_image.h nvmedia_2d.h nvmedia_image_nvscibuf.h nvmedia_2d_nvscisync.h; do
    [[ -f $NVMEDIA_INCLUDE_DIR/$header ]] || fail "missing legacy NvMedia header $header"
done
[[ -n ${NVMEDIA_LIB_DIR:-} && -f $NVMEDIA_LIB_DIR/libnvmedia.so ]] || fail "set NVMEDIA_LIB_DIR to target libnvmedia.so"
driver_dir=${CUDA_DRIVER_LIB_DIR:-$CUDA_HOME/targets/aarch64-linux/lib/stubs}
[[ -f $driver_dir/libcuda.so ]] || fail "set CUDA_DRIVER_LIB_DIR to aarch64 libcuda.so or the toolkit driver stubs"
"$CUDA_HOME/bin/nvcc" --target-directory=aarch64-linux -std=c++17 -O2 \
    -gencode "arch=compute_$CUDA_SM,code=sm_$CUDA_SM" -ccbin "$CROSS_CXX" \
    -Xcompiler "--sysroot=$TARGET_SYSROOT" -Xlinker "--sysroot=$TARGET_SYSROOT" \
    -I"$src" -I"$src/include" -I"$NVSCI_INCLUDE_DIR" -I"$NVMEDIA_INCLUDE_DIR" \
    "$src/cuda_nv_sci_nv_media_demo.cpp" "$src/cuda_nv_sci_nv_media.cpp" \
    "$src/cuda_consumer.cu" "$src/nvmedia_producer.cpp" "$src/nvsci_setup.cpp" "$src/sgi_image.cpp" \
    "$src/nvmedia_utils/cmdline.cpp" "$src/nvmedia_utils/config_parser.cpp" \
    "$src/nvmedia_utils/image_utils.cpp" "$src/nvmedia_utils/log_utils.cpp" "$src/nvmedia_utils/misc_utils.cpp" \
    -L"$NVSCI_LIB_DIR" -L"$NVMEDIA_LIB_DIR" -L"$driver_dir" \
    -Xlinker -rpath-link -Xlinker "$NVSCI_LIB_DIR" -Xlinker -rpath-link -Xlinker "$NVMEDIA_LIB_DIR" \
    -lnvmedia -lnvscibuf -lnvscisync -lcuda -Xcompiler -pthread -o "$2"

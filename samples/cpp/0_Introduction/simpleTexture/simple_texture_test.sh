#!/bin/sh
# MIT License
#
# Copyright (c) 2025 CUI Xin (崔 欣)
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

set -eu
LC_ALL=C
export LC_ALL
demo=$1
tmp=$(mktemp -d)
trap 'rm -f "$tmp/input.pgm" "$tmp/ref.pgm" "$tmp/output.pgm" "$tmp/bad.pgm" "$tmp/wrong.pgm" "$tmp/link.pgm"; rmdir "$tmp"' EXIT

"$demo" --output "$tmp/output.pgm"
test -s "$tmp/output.pgm"

awk 'BEGIN {
  printf "P5\n# rectangular input\n5 3\n255\n"
  for (y=0; y<3; y++) for (x=0; x<5; x++) printf "%c", (x*31+y*53+10)%256
}' > "$tmp/input.pgm"
awk '
function floor(x) { return x < int(x) ? int(x)-1 : int(x) }
function wrap(x,n) { x=x%n; return x<0 ? x+n : x }
function pixel(x,y) { return (wrap(x,5)*31+wrap(y,3)*53+10)%256 }
BEGIN {
  printf "P5\n5 3\n255\n"
  for (y=0; y<3; y++) for (x=0; x<5; x++) {
    u=x-2.5; v=y-1.5
    tx=u*cos(0.5)-v*sin(0.5)+2; ty=v*cos(0.5)+u*sin(0.5)+1
    x0=floor(tx); y0=floor(ty); fx=tx-x0; fy=ty-y0
    a=pixel(x0,y0)*(1-fx)+pixel(x0+1,y0)*fx
    b=pixel(x0,y0+1)*(1-fx)+pixel(x0+1,y0+1)*fx
    printf "%c", int(a*(1-fy)+b*fy)
  }
}' > "$tmp/ref.pgm"
"$demo" --input "$tmp/input.pgm" --reference "$tmp/ref.pgm" --output "$tmp/output.pgm"

printf 'P5\n5 3\n255\nx' > "$tmp/bad.pgm"
printf 'P5\n1 1\n255\n\000' > "$tmp/wrong.pgm"
ln -s "$tmp/input.pgm" "$tmp/link.pgm"
if "$demo" --input "$tmp/bad.pgm" --reference "$tmp/ref.pgm" --output "$tmp/output.pgm"; then
  echo "Expected truncated image to fail" >&2; exit 1
fi
if "$demo" --input "$tmp/input.pgm" --reference "$tmp/wrong.pgm" --output "$tmp/output.pgm"; then
  echo "Expected mismatched dimensions to fail" >&2; exit 1
fi
awk 'BEGIN { printf "P5\n5 3\n255\n"; for (i=0; i<15; i++) printf "%c", 0 }' > "$tmp/wrong.pgm"
if "$demo" --input "$tmp/input.pgm" --reference "$tmp/wrong.pgm" --output "$tmp/output.pgm"; then
  echo "Expected incorrect reference pixels to fail" >&2; exit 1
fi
if "$demo" --input "$tmp/input.pgm" --reference "$tmp/ref.pgm" --output "$tmp/link.pgm"; then
  echo "Expected input overwrite to fail" >&2; exit 1
fi
if "$demo" --input "$tmp/input.pgm" --reference "$tmp/ref.pgm" --output "$tmp/ref.pgm"; then
  echo "Expected reference overwrite to fail" >&2; exit 1
fi
if "$demo" --input "$tmp/input.pgm" --reference "$tmp/ref.pgm" --output "$tmp/missing/output.pgm"; then
  echo "Expected output write to fail" >&2; exit 1
fi
if "$demo" --input "$tmp/input.pgm"; then
  echo "Expected unpaired input to fail" >&2; exit 1
fi
if "$demo" --unknown; then
  echo "Expected unknown option to fail" >&2; exit 1
fi

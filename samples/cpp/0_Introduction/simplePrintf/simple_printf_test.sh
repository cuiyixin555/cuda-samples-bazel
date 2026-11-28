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
output=$("$1")
printf '%s\n' "$output"

if [ "$(printf '%s\n' "$output" | wc -l)" -ne 33 ] ||
   [ "$(printf '%s\n' "$output" | grep -Fxc 'Test PASSED')" -ne 1 ]; then
  echo "Unexpected output line count or status" >&2
  exit 1
fi
for block in 0 1 2 3; do
  for thread in 0 1 2 3 4 5 6 7; do
    expected="[$block, $thread]: Value is: 10"
    if [ "$(printf '%s\n' "$output" | grep -Fxc "$expected")" -ne 1 ]; then
      echo "Missing or duplicate output: $expected" >&2
      exit 1
    fi
  done
done

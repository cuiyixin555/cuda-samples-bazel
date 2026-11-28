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

demo=$1
module=$2
for count in 1 255 256 257 50000; do
  "$demo" "$module" "$count"
done
"$demo" "$module"

for invalid in "" 0 -1 +1 abc 12x 2147483648; do
  if "$demo" "$module" "$invalid"; then
    echo "Expected invalid element count to fail: '$invalid'" >&2
    exit 1
  fi
done
if "$demo" "$module.missing"; then
  echo "Expected a missing module to fail" >&2
  exit 1
fi
if "$demo" "$0"; then
  echo "Expected an invalid module to fail" >&2
  exit 1
fi
if "$demo" ""; then
  echo "Expected an empty module path to fail" >&2
  exit 1
fi
if "$demo"; then
  echo "Expected a missing module argument to fail" >&2
  exit 1
fi
if "$demo" "$module" 1 extra; then
  echo "Expected extra arguments to fail" >&2
  exit 1
fi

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
skipped=0
for mode in allocated registered; do
  if [ "$mode" = allocated ]; then
    set -- "$demo"
  else
    set -- "$demo" --use_generic_memory
  fi
  if "$@"; then
    :
  else
    status=$?
    if [ "$status" -ne 77 ]; then
      echo "$mode mode failed with exit code $status" >&2
      exit "$status"
    fi
    echo "$mode mode skipped" >&2
    skipped=1
  fi
done

if "$demo" --invalid; then
  echo "Expected invalid arguments to fail" >&2
  exit 1
fi

if [ "$skipped" -ne 0 ]; then
  exit 77
fi

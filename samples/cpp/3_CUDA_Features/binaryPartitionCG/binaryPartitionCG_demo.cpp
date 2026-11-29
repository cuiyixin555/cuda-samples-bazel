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
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "binaryPartitionCG.h"

#include <cstdio>
#include <numeric>
#include <vector>

int main()
{
    constexpr int count = 1 << 16;
    std::vector<int> input(count);
    int expectedOddCount = 0;
    int expectedSums[2] = {};
    for (int i = 0; i < count; ++i) {
        input[i] = (i * 37 + 11) % 101;
        const int odd = input[i] & 1;
        expectedOddCount += odd;
        expectedSums[odd] += input[i];
    }

    int oddCount = 0;
    int sums[2] = {};
    const cudaError_t result = runBinaryPartition(input.data(), count, &oddCount, sums);
    if (result != cudaSuccess) {
        std::fprintf(stderr, "binary partition failed: %s\n", cudaGetErrorString(result));
        return 1;
    }
    const bool passed = oddCount == expectedOddCount && sums[0] == expectedSums[1] && sums[1] == expectedSums[0];
    std::printf("Binary partition odd count: %d / %d\n", oddCount, count);
    std::printf("Odd sum: %d, even sum: %d\n", sums[0], sums[1]);
    std::printf("Result = %s\n", passed ? "PASS" : "FAIL");
    return passed ? 0 : 1;
}

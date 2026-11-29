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

#include "warpAggregatedAtomicsCG.h"

#include <cstdio>
#include <vector>

int main()
{
    constexpr int count = 1 << 17;
    constexpr int buckets = 5;
    std::vector<int> input(count), values(count), filtered(count), expectedFiltered;
    std::vector<int> expectedCounts(buckets, 0), expectedMax(buckets, 0);
    for (int i = 0; i < count; ++i) {
        input[i] = (i * 13 + i / 7) % buckets;
        values[i] = (i * 7919 + 17) % 100003;
        if (input[i] > 0) expectedFiltered.push_back(input[i]);
        ++expectedCounts[input[i]];
        if (values[i] > expectedMax[input[i]]) expectedMax[input[i]] = values[i];
    }

    int filteredCount = 0;
    std::vector<int> counts(buckets), maxima(buckets);
    cudaError_t error = runWarpAggregatedAtomics(input.data(), values.data(), count, buckets,
                                                 filtered.data(), &filteredCount, counts.data(), maxima.data());
    if (error != cudaSuccess) {
        std::fprintf(stderr, "warp aggregated atomics failed: %s\n", cudaGetErrorString(error));
        return 1;
    }
    std::vector<int> actualFrequency(buckets, 0), expectedFrequency(buckets, 0);
    for (int value : expectedFiltered) ++expectedFrequency[value];
    bool passed = filteredCount == static_cast<int>(expectedFiltered.size()) &&
                  counts == expectedCounts && maxima == expectedMax;
    for (int i = 0; i < filteredCount && passed; ++i) ++actualFrequency[filtered[i]];
    passed = passed && actualFrequency == expectedFrequency;
    std::printf("Filtered %d of %d elements; bucket counts and maxima checked\n", filteredCount, count);
    std::printf("Result = %s\n", passed ? "PASS" : "FAIL");
    return passed ? 0 : 1;
}

#include "rtp_llm/cpp/models/PpuFa3Profiles.h"
#include "rtp_llm/cpp/normal_engine/BatchPrefixGraphValidation.h"
#include <iostream>
#include <stdexcept>
using namespace rtp_llm;
#define REQUIRE(x)                                                                                                     \
    do {                                                                                                               \
        if (!(x))                                                                                                      \
            throw std::runtime_error(#x);                                                                              \
    } while (false)

int main() {
    const int32_t a[]{11, 23, 37}, b[]{11, 23, 41}, conflict[]{11, 23, 37};
    const int64_t keys[]{101, 102}, mismatch[]{101, 103};
    const auto    validate = [&](const int32_t* second, int q, int epoch, const int64_t* k) {
        BatchPrefixGraphValidation v;
        return v.add(b, 3, k, 2, 64, 32, 128, 64, epoch) && v.add(second, 3, keys, 2, 64, q, 64, 0, 7) && v.valid();
    };
    REQUIRE(validate(a, 96, 7, keys));
    REQUIRE(!validate(a, 32, 7, keys));
    REQUIRE(!validate(a, 96, 8, keys));
    REQUIRE(!validate(a, 96, 7, mismatch));
    REQUIRE(!validate(b, 96, 7, keys));
    BatchPrefixGraphValidation missing;
    REQUIRE(missing.add(b, 3, keys, 2, 64, 32, 128, 64, 7));
    REQUIRE(!missing.valid());
    BatchPrefixGraphValidation duplicate;
    REQUIRE(duplicate.add(a, 3, keys, 2, 64, 96, 64, 0, 7));
    REQUIRE(!duplicate.add(conflict, 3, keys, 2, 64, 32, 128, 64, 7));
    BatchPrefixGraphValidation partial;
    REQUIRE(!partial.add(a, 3, keys, 2, 64, 32, 63, 0, 7));
    const std::vector<int> grid{64, 128, 192, 256};
    auto                   buckets = parsePpuFa3PrefixBuckets("64,128,192", grid);
    REQUIRE(buckets.size() == 3);
    for (auto bad : {"", "0", "128,", "128,128", "32", "64:1", "256,128"}) {
        try {
            parsePpuFa3PrefixBuckets(bad, grid);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    REQUIRE(ppuFa3PrefixRequests(32, 32) == 0);
    REQUIRE(ppuFa3PrefixRequests(64, 32) == 1);
    REQUIRE(ppuFa3PrefixRequests(320, 32) == 9);
    REQUIRE(ppuFa3PrefixRequests(768, 32) == 23);
    REQUIRE(ppuFa3PrefixRequests(1536, 32) == 32);
    REQUIRE(ppuFa3PrefixLayoutMatches(320, 9, 304, 5));
    REQUIRE(!ppuFa3PrefixLayoutMatches(320, 32, 304, 5));
    REQUIRE(!ppuFa3PrefixLayoutMatches(320, 9, 159, 5));
    REQUIRE(ppuFa3PrefixLayoutMatches(320, 9, 160, 5));
    REQUIRE(ppuFa3PrefixLayoutMatches(320, 9, 320, 5));
    REQUIRE(!ppuFa3PrefixLayoutMatches(320, 9, 257, 4));
    REQUIRE(!ppuFa3PrefixLayoutMatches(320, 3, 192, 3));
    REQUIRE(ppuFa3PrefixLayoutMatches(128, 3, 128, 2));
    REQUIRE(!ppuFa3PrefixLayoutMatches(128, 3, 65, 1));
    REQUIRE(!ppuFa3PrefixLayoutMatches(INT32_MAX, INT32_MAX, 64, 1));
    REQUIRE(!ppuFa3PrefixLayoutMatches(256, 7, 256, 8));
    REQUIRE(!ppuFa3PrefixLayoutMatches(256, 7, 0, 0));
    REQUIRE(ppuFa3PrefixLayoutMatches(768, 23, 768, 16));
    REQUIRE(ppuFa3PrefixLayoutMatches(1536, 32, 1536, 32));
    int32_t q[]{96, 32}, p[]{64, 128};
    REQUIRE(ppuFa3PrefixBucket(grid, buckets, q, p, 2, 160) == 128);
    REQUIRE(ppuFa3PrefixBucket(grid, buckets, q, p, 2, 159) == 0);
    REQUIRE(ppuFa3PrefixBucket(grid, {192}, q, p, 2, 160) == 0);
    int32_t cu[]{0, 96, 128, 128, 192}, kv[5]{}, padded[]{64, 128, 0, 0};
    REQUIRE(fillPpuFa3KvBoundaries(cu, padded, 4, kv));
    REQUIRE(kv[0] == 0 && kv[1] == 160 && kv[2] == 320 && kv[3] == 320 && kv[4] == 384);
    padded[1] = INT32_MAX;
    REQUIRE(!fillPpuFa3KvBoundaries(cu, padded, 4, kv));
    std::cout << "prefix validation and routing passed\n";
}

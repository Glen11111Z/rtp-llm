#include "rtp_llm/cpp/cuda_graph/generation_prefill_cuda_graph_replay_metadata.h"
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

// Probe both catalogs with identical writer, consumer and boundary layouts.
void checkUnifiedProfiles() {
    std::vector<int> grid;
    for (int t = 64; t <= 2048; t += 64)
        grid.push_back(t);
    const auto fa3 = ppuUnifiedProfiles(grid, 32, false);
    const auto fi  = ppuUnifiedProfiles(grid, 32, true);
    REQUIRE(fa3.size() == 15);
    REQUIRE(fi.size() == grid.size());
    for (const auto& profile : fa3) {
        REQUIRE(ppuFa3PrefixCaptureFits(profile.tokens, profile.requests));
        REQUIRE(profile.query_limit == profile.tokens);
    }
    for (const auto& profile : fi)
        REQUIRE(profile.requests == 32);

    const int32_t zeros[33] = {};
    const int32_t reused[5] = {64, 128, 128, 128, 128};
    const auto    check     = [&](const std::vector<PpuFa3Profile>& profiles,
                                  std::vector<int32_t>              q,
                                  const int32_t*                    p,
                                  bool                              snapshot,
                                  int                               expected) {
        const auto i = selectPpuUnifiedProfile(profiles, q.data(), p, q.size(), 2048, snapshot, 64);
        REQUIRE((i == profiles.size() ? 0 : profiles[i].tokens) == expected);
    };
    check(fa3, {80, 16, 16, 16, 16}, reused, true, 192);   // N/B < 32
    check(fa3, {117, 51, 51, 51, 51}, reused, true, 384);  // N/B > 64
    check(fa3, {117, 51, 51, 51, 51}, zeros, false, 384);
    check(fa3, std::vector<int32_t>(16, 8), zeros, false, 640);
    check(fi, std::vector<int32_t>(16, 8), zeros, false, 128);
    check(fi, {80, 16, 16, 16, 16}, reused, true, 192);
    for (const auto* catalog : {&fi, &fa3}) {
        check(*catalog, {80, 16, 16, 16, 16}, reused, false, 0);
        check(*catalog, {1985}, reused, true, 0);
        check(*catalog, {1984}, reused, true, catalog == &fi ? 1984 : 2048);
        check(*catalog, {0}, zeros, false, 0);
        check(*catalog, std::vector<int32_t>(33, 1), zeros, false, 0);
        check(*catalog, {1024, 1025}, zeros, false, 0);
        const int32_t invalid[] = {63};
        check(*catalog, {1}, invalid, true, 0);
        // Every (batch, total) must fit some graph in this production grid.
        for (int b = 1; b <= 32; ++b) {
            std::vector<int32_t> q(b, 1);
            for (int n = b; n <= 2048; ++n) {
                q[0]   = n - b + 1;
                auto i = selectPpuUnifiedProfile(*catalog, q.data(), zeros, b, 2048, false, 64);
                REQUIRE(i < catalog->size());
                REQUIRE((*catalog)[i].requests >= b && (*catalog)[i].tokens >= n);
                REQUIRE(i == 0 || (*catalog)[i - 1].tokens < n || (*catalog)[i - 1].requests < b);
            }
        }
    }
}

void checkPageSizes() {
    const int32_t q[] = {48, 16};
    for (bool flashinfer : {false, true}) {
        const auto profiles = ppuUnifiedProfiles({64, 128, 192}, 4, flashinfer);
        for (int page : {16, 17, 32, 48, 64, 128}) {
            const auto matches = [&](int prefix, bool snapshot, int kernel_page) {
                const int32_t p[] = {page, prefix};
                return selectPpuUnifiedProfile(profiles, q, p, 2, 2048, snapshot, kernel_page) < profiles.size();
            };
            REQUIRE(matches(3 * page, true, page));
            REQUIRE(!matches(3 * page, true, 2 * page));
            REQUIRE(!matches(3 * page, true, 0));
            REQUIRE(!matches(3 * page - 1, true, page));
            REQUIRE(!matches(3 * page, false, page));
        }

        std::vector<int> grid;
        for (int t = 64; t <= 2048; t += 64)
            grid.push_back(t);
        const auto full = ppuUnifiedProfiles(grid, 20, flashinfer);
        for (int history : {0, 16, 32, 48}) {
            std::vector<int32_t> lengths(20, 45), prefixes(20, 48);
            lengths[0] += 48 - history;
            prefixes[0] = history;
            const auto i = selectPpuUnifiedProfile(full, lengths.data(), prefixes.data(), 20, 2048, true, 16);
            REQUIRE(i < full.size() && full[i].tokens == 960 && full[i].requests == 20);
        }
    }
    const int32_t writer[]{11, 23, 37, 41}, reader[]{11, 23, 37, 53};
    const int64_t keys[]{101, 102, 103}, mismatch[]{101, 102, 104};
    const auto validate = [&](int width, int written, const int64_t* reader_keys) {
        BatchPrefixGraphValidation v(16);
        return v.add(reader, width, reader_keys, 3, 16, 16, 48, 32, 7)
               && v.add(writer, width, keys, 3, 16, written, 16, 0, 7) && v.valid();
    };
    REQUIRE(validate(4, 48, keys));
    REQUIRE(!validate(3, 48, keys));
    REQUIRE(!validate(4, 31, keys));
    REQUIRE(!validate(4, 48, mismatch));

    // A cache key may span multiple kernel pages. Only full blocks are shared.
    for (int page : {16, 17, 32, 48, 64, 128}) {
        const int block = 2 * page;
        BatchPrefixGraphValidation split(page);
        REQUIRE(split.add(reader, 4, keys, 2, block, page, block, block, 7));
        REQUIRE(split.add(writer, 4, keys, 2, block, block, 0, 0, 7));
        REQUIRE(split.valid());
        BatchPrefixGraphValidation half(page);
        REQUIRE(!half.add(reader, 4, keys, 2, block, page, page, page, 7));
        REQUIRE(!half.add(reader, 4, keys, 2, block - 1, page, 0, 0, 7));
    }
    BatchPrefixGraphValidation zero(0);
    REQUIRE(!zero.add(reader, 4, keys, 2, 16, 16, 0, 0, 7));
}

int main() {
    checkPageSizes();
    checkUnifiedProfiles();
    const int32_t a[]{11, 23, 37}, b[]{11, 23, 41}, conflict[]{11, 23, 37};
    const int64_t keys[]{101, 102}, mismatch[]{101, 103};
    const auto    validate = [&](const int32_t* second, int q, int epoch, const int64_t* k) {
        BatchPrefixGraphValidation v(64);
        return v.add(b, 3, k, 2, 64, 32, 128, 64, epoch) && v.add(second, 3, keys, 2, 64, q, 64, 0, 7) && v.valid();
    };
    REQUIRE(validate(a, 96, 7, keys));
    REQUIRE(!validate(a, 32, 7, keys));
    REQUIRE(!validate(a, 96, 8, keys));
    REQUIRE(!validate(a, 96, 7, mismatch));
    REQUIRE(!validate(b, 96, 7, keys));
    BatchPrefixGraphValidation missing(64);
    REQUIRE(missing.add(b, 3, keys, 2, 64, 32, 128, 64, 7));
    REQUIRE(!missing.valid());
    BatchPrefixGraphValidation duplicate(64);
    REQUIRE(duplicate.add(a, 3, keys, 2, 64, 96, 64, 0, 7));
    REQUIRE(!duplicate.add(conflict, 3, keys, 2, 64, 32, 128, 64, 7));
    BatchPrefixGraphValidation partial(64);
    REQUIRE(!partial.add(a, 3, keys, 2, 64, 32, 63, 0, 7));
    REQUIRE(!ppuFa3ProfilesEnabled("", "0", "1", 1, true));
    REQUIRE(!ppuFa3ProfilesEnabled("", "1", "0", 1, true));
    REQUIRE(!ppuFa3ProfilesEnabled("", "1", "1", 2, true));
    REQUIRE(ppuFa3ProfilesEnabled("", "1", "", 1, true));
    REQUIRE(!ppuFa3ProfilesEnabled("off", "1", "1", 1, false));
    REQUIRE(ppuFa3ProfilesEnabled("off", "1", "1", 1, true));
    const std::vector<int> grid{64, 128, 192, 256};
    const auto buckets = automaticPpuFa3PrefixBuckets(grid, 32, true);
    REQUIRE(buckets == grid);
    REQUIRE(automaticPpuFa3PrefixBuckets(grid, 32, false).empty());
    REQUIRE(automaticPpuFa3PrefixBuckets(grid, 0, true).empty());
    REQUIRE(automaticPpuFa3PrefixBuckets({}, 32, true).empty());
    REQUIRE(automaticPpuFa3PrefixBuckets({32, 48, 63}, 32, true).empty());
    REQUIRE(automaticPpuFa3PrefixBuckets({32, 64, 128, 256, 512}, 1, true) == std::vector<int>{64});
    REQUIRE(automaticPpuFa3PrefixBuckets({64, 128, 256, 512}, 2, true) == std::vector<int>({64, 128}));
    // Sparse grids can serve a short request via the next real bucket.
    REQUIRE(automaticPpuFa3PrefixBuckets({96, 192, 256}, 1, true) == std::vector<int>{96});
    std::vector<int> production;
    for (int t = 64; t <= 2048; t += 64)
        production.push_back(t);
    const auto selected = automaticPpuFa3PrefixBuckets(production, 32, true);
    REQUIRE(selected == std::vector<int>({64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 960, 1024, 1216, 1536, 2048}));
    const auto short_profiles = parsePpuFa3Profiles("", production, 32);
    const auto prefix_profiles = ppuFa3PrefixProfiles(selected, short_profiles, 32);
    REQUIRE(prefix_profiles.size() == 23);
    REQUIRE(ppuFa3PrefixProfiles(selected, {}, 32).size() == 15);
    REQUIRE(ppuFa3PrefixProfiles({}, short_profiles, 32).empty());
    for (const auto& profile : prefix_profiles) {
        REQUIRE(profile.requests <= ppuFa3PrefixRequests(profile.tokens, 32));
        REQUIRE(ppuFa3PrefixCaptureFits(profile.tokens, profile.requests));
    }
    int32_t ordinary[]{48, 48}, cold[]{0, 0}, history_only[]{64, 64}, private_only[]{0, 64}, both[]{64, 128};
    REQUIRE(ppuFa3PrefixBucket(production, selected, ordinary, cold, 2, 2048) == 0);
    for (auto prefix : {history_only, private_only, both})
        REQUIRE(ppuFa3PrefixBucket(production, selected, ordinary, prefix, 2, 2048) == 128);
    // Nine rows of 64 would fit the next prefix graph. Never promote 576 to 640.
    std::vector<int32_t> omitted(9, 64);
    REQUIRE(ppuFa3PrefixBucket(production, selected, omitted.data(), omitted.data(), 9, 2048) == 0);
    REQUIRE(ppuFa3PrefixBucket(production, production, omitted.data(), omitted.data(), 9, 2048) == 576);
    for (int cap : {1, 2, 5, 16, 32, 64, 128, INT32_MAX}) {
        for (int step : {1, 31, 32, 55, 64, 96, 157, 512}) {
            std::vector<int> dense;
            for (int t = step; t <= 4096; t += step)
                dense.push_back(t);
            const auto auto_grid = automaticPpuFa3PrefixBuckets(dense, cap, true);
            REQUIRE(auto_grid.size() <= 15);
            REQUIRE(std::includes(dense.begin(), dense.end(), auto_grid.begin(), auto_grid.end()));
            for (auto t : auto_grid)
                REQUIRE(ppuFa3PrefixCaptureFits(t, ppuFa3PrefixRequests(t, cap)));
        }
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
    // Use the same Q planner as the native runner, then rebind prefix metadata
    // without modifying Q or padding. Reuse all buffers on the second call.
    int32_t lengths[]{96, 32, 64, -1}, offsets[192]{}, prefix[4]{}, history[]{64, 128, 64};
    REQUIRE(prepareGenerationPrefillCudaGraphReplayMetadata(lengths, 4, cu, 5, offsets, 192, 3, 3, 192, 192));
    REQUIRE(preparePpuFa3PrefixSlots(history, 3, cu, 4, prefix, kv));
    REQUIRE(cu[4] == 192 && prefix[3] == 0 && kv[4] == 448);
    lengths[0] = 64;
    REQUIRE(prepareGenerationPrefillCudaGraphReplayMetadata(lengths, 4, cu, 5, offsets, 192, 1, 3, 64, 192));
    REQUIRE(preparePpuFa3PrefixSlots(history, 1, cu, 4, prefix, kv));
    REQUIRE(prefix[0] == 64 && prefix[1] == 0 && prefix[2] == 0 && prefix[3] == 0);
    REQUIRE(cu[1] == 64 && cu[2] == 64 && cu[3] == 64 && cu[4] == 192);
    REQUIRE(kv[1] == 128 && kv[2] == 128 && kv[3] == 128 && kv[4] == 256);
    REQUIRE(!preparePpuFa3PrefixSlots(history, 4, cu, 4, prefix, kv));
    std::cout << "prefix validation and routing passed\n";
}

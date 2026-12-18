#pragma once

#include <algorithm>
#include <charconv>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace rtp_llm {

// Extra generation graphs only. Positive keys remain token/decode capacities.
struct PpuFa3Profile {
    int tokens;
    int requests;
    int query_limit;
    int key;

    bool accepts(int bucket, int batch, int total, int longest) const {
        // Do not cross a KV page until the different tilings have been
        // validated on multi-page prompts. Include the independent sentinel.
        const int limit = std::min(query_limit, 64);
        return bucket == tokens && batch > 0 && batch <= requests && total > 0 && total <= tokens
               && longest > 0 && longest <= limit && tokens - total <= limit;
    }
};

// Ordered T:R:L tuples. Each optional graph must have a same-T fallback.
inline std::vector<PpuFa3Profile>
parsePpuFa3Profiles(std::string_view spec, const std::vector<int>& buckets, int max_requests) {
    std::vector<PpuFa3Profile> profiles;
    auto invalid = [] { throw std::invalid_argument("Invalid PPU_FA3_FULL_PREFILL_GRAPH_PROFILES (expected T:R:L,...)"); };
    auto number = [&]() {
        int value = 0;
        const auto result = std::from_chars(spec.data(), spec.data() + spec.size(), value);
        if (result.ec != std::errc{} || value <= 0) {
            invalid();
        }
        spec.remove_prefix(result.ptr - spec.data());
        return value;
    };
    auto delimiter = [&](char expected) {
        if (spec.size() < 2 || spec.front() != expected) {
            invalid();
        }
        spec.remove_prefix(1);
    };
    while (!spec.empty()) {
        const int t = number();
        delimiter(':');
        const int r = number();
        delimiter(':');
        const int q = number();
        if (!std::binary_search(buckets.begin(), buckets.end(), t) || r > max_requests || q > t
            || (q == t && r == max_requests) || (q < t && (q > 64 || (t - 1) / q >= r))
            || profiles.size() >= 32) {
            invalid();
        }
        for (const auto& p : profiles) {
            if (p.tokens == t && p.requests == r && p.query_limit == q) {
                invalid();
            }
        }
        profiles.push_back({t, r, q, -1 - static_cast<int>(profiles.size())});
        if (!spec.empty()) {
            delimiter(',');
        }
    }
    return profiles;
}

}  // namespace rtp_llm

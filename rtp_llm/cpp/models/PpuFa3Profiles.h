#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace rtp_llm {

// The single-device FA3 path must not route by unaligned sequence-parallel buckets.
inline bool ppuFa3ProfilesEnabled(std::string_view spec,
                                  std::string_view full_prefill,
                                  std::string_view fa3_prefill,
                                  int              sequence_parallel_size) {
    return spec != "off" && full_prefill == "1" && fa3_prefill != "0" && sequence_parallel_size == 1;
}

// The key is for PPU diagnostics only. Native CUDA graph keys stay unchanged.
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

// Buckets are sorted and unique. A 48-token estimate targets short prompts;
// the 64-token per-sequence bound still has to cover the entire capture.
// Limit extra runners to eight small buckets plus one near a full batch.
inline std::vector<PpuFa3Profile> automaticPpuFa3Profiles(const std::vector<int>& buckets, int max_requests) {
    constexpr int              kTypicalLength = 48;
    constexpr int              kPageSize      = 64;
    constexpr size_t           kMaxProfiles   = 9;
    std::vector<PpuFa3Profile> profiles;
    const int64_t              full_batch = static_cast<int64_t>(max_requests) * kTypicalLength;
    for (const int t : buckets) {
        if (t <= 0 || (t - 1) / kPageSize >= max_requests) {
            continue;
        }
        const int q = std::min(t, kPageSize);
        const int r = std::min(max_requests, std::max((t - 1) / kPageSize + 1, t / kTypicalLength));
        if (r == max_requests && q == t) {
            continue;  // Identical to the generic graph.
        }
        if (profiles.size() < kMaxProfiles) {
            profiles.push_back({t, r, q, -1 - static_cast<int>(profiles.size())});
        } else if (t >= full_batch && t - full_batch <= q && profiles.back().tokens < full_batch) {
            // Keep the ninth smallest bucket if no existing bucket can serve this batch.
            profiles.back() = {t, r, q, profiles.back().key};
            break;
        }
    }
    return profiles;
}

// Ordered T:R:L tuples. Each optional graph must have a same-T fallback.
inline std::vector<PpuFa3Profile>
parsePpuFa3Profiles(std::string_view spec, const std::vector<int>& buckets, int max_requests) {
    if (spec.empty() || spec == "auto") {
        return automaticPpuFa3Profiles(buckets, max_requests);
    }
    if (spec == "off") {
        return {};
    }
    std::vector<PpuFa3Profile> profiles;
    auto                       invalid = [] {
        throw std::invalid_argument("Invalid PPU_FA3_FULL_PREFILL_GRAPH_PROFILES (expected off, auto or T:R:L,...)");
    };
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

// Returns a profile index or profiles.size() for the original generation runner.
// Always pick the original token bucket first. Never promote a request to a
// larger bucket just because that bucket has an optional graph.
inline size_t selectPpuFa3Profile(const std::vector<PpuFa3Profile>& profiles,
                                  const std::vector<int>&           buckets,
                                  const int32_t*                    lengths,
                                  int                               batch) {
    if (!lengths || batch <= 0) {
        return profiles.size();
    }
    int64_t total   = 0;
    int     longest = 0;
    for (int i = 0; i < batch; ++i) {
        if (lengths[i] <= 0 || lengths[i] > 64) {
            return profiles.size();
        }
        total += lengths[i];
        longest = std::max(longest, static_cast<int>(lengths[i]));
    }
    const auto bucket = std::lower_bound(buckets.begin(), buckets.end(), total);
    if (bucket != buckets.end()) {
        for (size_t i = 0; i < profiles.size(); ++i) {
            if (profiles[i].accepts(*bucket, batch, static_cast<int>(total), longest)) {
                return i;
            }
        }
    }
    return profiles.size();
}

}  // namespace rtp_llm

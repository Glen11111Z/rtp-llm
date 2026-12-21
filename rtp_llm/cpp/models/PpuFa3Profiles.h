#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace rtp_llm {

// The single-device FA3 path must not route by unaligned sequence-parallel buckets.
inline bool ppuFa3ProfilesEnabled(std::string_view spec,
                                  std::string_view full_prefill,
                                  std::string_view fa3_prefill,
                                  int              sequence_parallel_size,
                                  bool             reuse_enabled = false) {
    // "off" disables short-query profiles only. Generic prefix graphs
    // still require a router when the engine supports prefix reuse.
    return (spec != "off" || reuse_enabled) && full_prefill == "1" && fa3_prefill != "0" && sequence_parallel_size == 1;
}

// The key is for PPU diagnostics only. Native CUDA graph keys stay unchanged.
struct PpuFa3Profile {
    int tokens;
    int requests;
    int query_limit;
    int key;

    bool accepts(int bucket, int batch, int total, int longest) const {
        // Bound both the query and scratch row by the short-query profile.
        // A 64-token query may span four 16-token KV pages.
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
    constexpr int              kMaxQuery      = 64;
    constexpr size_t           kMaxProfiles   = 9;
    std::vector<PpuFa3Profile> profiles;
    const int64_t              full_batch = static_cast<int64_t>(max_requests) * kTypicalLength;
    for (const int t : buckets) {
        if (t <= 0 || (t - 1) / kMaxQuery >= max_requests) {
            continue;
        }
        const int q = std::min(t, kMaxQuery);
        const int r = std::min(max_requests, std::max((t - 1) / kMaxQuery + 1, t / kTypicalLength));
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

// The validated PPU FA3 build can produce different BF16 results when the
// mean Q length crosses either side of [32, 64], even for identical Q/K/V.
// Require both layouts to stay inside this measured range. Count the dummy
// sequence only for the captured layout. This is not a general FA3 ABI.
inline int ppuFa3PrefixRequests(int tokens, int max_requests) {
    return std::max(0, std::min(max_requests, tokens / 32 - 1));
}

inline bool ppuFa3PrefixCaptureFits(int tokens, int requests) {
    const int64_t slots = static_cast<int64_t>(requests) + 1;
    return requests > 0 && 32 * slots <= tokens && tokens <= 64 * slots;
}

inline bool ppuFa3PrefixLayoutMatches(int tokens, int requests, int total, int batch) {
    return batch > 0 && batch <= requests && total <= tokens && int64_t{32} * batch <= total
           && total <= int64_t{64} * batch && ppuFa3PrefixCaptureFits(tokens, requests);
}

// The generation grid is sorted and unique. Only capture reachable shapes:
// a previous bucket already covering 64 * max_requests leaves no valid Q total.
inline std::vector<int>
automaticPpuFa3PrefixBuckets(const std::vector<int>& grid, int max_requests, bool reuse_enabled) {
    if (!reuse_enabled || max_requests <= 0)
        return {};
    const int64_t max_q = int64_t{64} * max_requests;
    std::vector<int> eligible;
    for (int t : grid) {
        const int r = ppuFa3PrefixRequests(t, max_requests);
        if (ppuFa3PrefixCaptureFits(t, r))
            eligible.push_back(t);
        if (t >= max_q)
            break;
    }

    // Bound extra graph memory. Keep the eight smallest shapes, then project
    // the measured large-batch anchors onto this deployment's existing grid.
    // Selection at replay still uses the original grid, never a promoted bucket.
    constexpr size_t kSmall = 8;
    constexpr int    kAnchors[] = {10, 12, 15, 16, 19, 24, 32};  // fractions of 32
    if (eligible.size() <= kSmall + std::size(kAnchors))
        return eligible;
    std::vector<int> selected(eligible.begin(), eligible.begin() + kSmall);
    const int64_t span = std::min<int64_t>(eligible.back(), max_q);
    for (int anchor : kAnchors) {
        const auto it = std::lower_bound(eligible.begin(), eligible.end(), (span * anchor + 31) / 32);
        if (it != eligible.end() && *it > selected.back())
            selected.push_back(*it);
    }
    return selected;
}

inline std::vector<PpuFa3Profile> ppuFa3PrefixProfiles(const std::vector<int>&           buckets,
                                                       const std::vector<PpuFa3Profile>& profiles,
                                                       int                               max_requests) {
    std::vector<PpuFa3Profile> result;
    for (int t : buckets) {
        const int requests = ppuFa3PrefixRequests(t, max_requests);
        if (!requests)
            continue;
        auto add = [&](int r, int q) {
            if (ppuFa3PrefixCaptureFits(t, r))
                result.push_back({t, r, q, -2 - static_cast<int>(profiles.size() + result.size())});
        };
        for (const auto& p : profiles)
            if (p.tokens == t && p.requests <= requests && p.query_limit < t)
                add(p.requests, p.query_limit);
        add(requests, t);
    }
    return result;
}

// The unified policy routes zero-prefix writers and prefix readers through
// the same paged family. Only FA3 needs the measured capture geometry. The
// FlashInfer scheduler has its own bounds and always uses the configured R.
inline std::vector<PpuFa3Profile> ppuUnifiedProfiles(const std::vector<int>& grid, int max_requests, bool flashinfer) {
    if (max_requests <= 0)
        return {};
    if (!flashinfer)
        return ppuFa3PrefixProfiles(automaticPpuFa3PrefixBuckets(grid, max_requests, true), {}, max_requests);
    std::vector<PpuFa3Profile> out;
    for (const int t : grid) {
        if (t > 0)
            out.push_back({t, max_requests, t, -2 - static_cast<int>(out.size())});
    }
    return out;
}

// Only generic graphs are eligible. They can absorb a multi-page padding
// row. Never admit a non-zero prefix without the engine's validated snapshot.
inline size_t selectPpuUnifiedProfile(const std::vector<PpuFa3Profile>& profiles,
                                      const int32_t*                    q,
                                      const int32_t*                    prefix,
                                      int                               batch,
                                      int                               limit,
                                      bool                              has_snapshot,
                                      int                               page_size) {
    const auto miss = profiles.size();
    if (!q || !prefix || batch <= 0 || limit <= 0 || page_size <= 0)
        return miss;
    int64_t total = 0, history = 0;
    for (int i = 0; i < batch; ++i) {
        if (q[i] <= 0 || prefix[i] < 0 || prefix[i] % page_size != 0 || q[i] > limit - prefix[i])
            return miss;
        total += q[i];
        history += prefix[i];
    }
    if (history && !has_snapshot)
        return miss;
    for (size_t i = 0; i < profiles.size(); ++i) {
        const auto& p = profiles[i];
        if (p.requests >= batch && p.query_limit == p.tokens && total <= p.tokens && p.tokens <= limit
            && history + p.tokens <= INT32_MAX)
            return i;
    }
    return miss;
}

inline int ppuFa3PrefixBucket(const std::vector<int>& grid,
                              const std::vector<int>& allowed,
                              const int32_t*          q,
                              const int32_t*          p,
                              int                     batch,
                              int                     limit) {
    int64_t total = 0, kv = 0;
    for (int i = 0; i < batch; ++i) {
        if (q[i] <= 0 || p[i] < 0 || q[i] > limit - p[i])
            return 0;
        total += q[i];
        kv += p[i];
    }
    if (!kv)
        return 0;
    const auto it = std::lower_bound(grid.begin(), grid.end(), total);
    return it != grid.end() && kv + *it <= INT32_MAX && std::binary_search(allowed.begin(), allowed.end(), *it) ? *it :
                                                                                                                  0;
}

inline bool fillPpuFa3KvBoundaries(const int32_t* cu, const int32_t* prefix, int slots, int32_t* kv) {
    int64_t sum = 0;
    kv[0]       = 0;
    for (int i = 0; i < slots; ++i) {
        sum += prefix[i];
        if (prefix[i] < 0 || cu[i + 1] < cu[i] || sum + cu[i + 1] > INT32_MAX)
            return false;
        kv[i + 1] = static_cast<int32_t>(sum + cu[i + 1]);
    }
    return true;
}

// Replaying a smaller batch must not inherit the previous batch's prefix
// lengths. The final slot is always reserved for padding, never for a prefix.
inline bool
preparePpuFa3PrefixSlots(const int32_t* src, int batch, const int32_t* cu, int slots, int32_t* dst, int32_t* kv) {
    if (batch <= 0 || batch >= slots)
        return false;
    std::copy_n(src, batch, dst);
    std::fill(dst + batch, dst + slots, 0);
    return fillPpuFa3KvBoundaries(cu, dst, slots, kv);
}

}  // namespace rtp_llm

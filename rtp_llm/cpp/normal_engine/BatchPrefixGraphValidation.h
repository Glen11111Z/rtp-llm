#pragma once
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rtp_llm {
// Only full device blocks can be shared. A private page must be supplied by
// exactly one full write in the same forward, irrespective of row order.
class BatchPrefixGraphValidation {
    struct Page {
        int32_t id;
        int     index;
        int64_t key;
        int64_t epoch;
        bool    complete;
    };
    std::unordered_map<int32_t, Page> writers_;
    std::vector<Page>                 readers_;

public:
    bool add(const int32_t* pages,
             int            width,
             const int64_t* keys,
             int            key_count,
             int            block,
             int            q,
             int            p,
             int            shared,
             int64_t        epoch) {
        if (!pages || block <= 0 || block % 64 || p < 0 || q <= 0 || p > INT32_MAX - q || p % block || shared < 0
            || shared > p || shared % block || (shared && epoch <= 0) || (p + q - 1) / 64 >= width)
            return false;
        const int                   history = p - shared;
        std::unordered_set<int32_t> seen;
        for (int j = 0; j <= (p + q - 1) / 64; ++j) {
            const int32_t id = pages[j];
            if (id <= 0 || !seen.insert(id).second)
                return false;
            const int  idx   = j / (block / 64);
            const bool known = keys && idx < key_count;
            Page       item{id, j, known ? keys[idx] : 0, epoch, known && j < (p + q) / 64};
            if (j >= p / 64) {
                if (!writers_.emplace(id, item).second)
                    return false;
            } else {
                if (j < history / 64)
                    item.epoch = 0;
                else if (!known)
                    return false;
                readers_.push_back(item);
            }
        }
        return true;
    }
    bool valid() const {
        for (const auto& r : readers_) {
            const auto it = writers_.find(r.id);
            if (!r.epoch) {
                if (it != writers_.end())
                    return false;
                continue;
            }
            if (it == writers_.end())
                return false;
            const auto& w = it->second;
            if (!w.complete || w.index != r.index || w.epoch != r.epoch || w.key != r.key)
                return false;
        }
        return true;
    }
};
}  // namespace rtp_llm

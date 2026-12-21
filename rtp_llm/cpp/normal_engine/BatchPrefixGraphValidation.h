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
    const int                          page_size_;
    std::unordered_map<int32_t, Page> writers_;
    std::vector<Page>                 readers_;

public:
    explicit BatchPrefixGraphValidation(int page_size): page_size_(page_size) {}

    bool add(const int32_t* pages,
             int            width,
             const int64_t* keys,
             int            key_count,
             int            block,
             int            q,
             int            p,
             int            shared,
             int64_t        epoch) {
        if (!pages || page_size_ <= 0 || block <= 0 || block % page_size_ || p < 0 || q <= 0 || p > INT32_MAX - q
            || p % block || shared < 0 || shared > p || shared % block || (shared && epoch <= 0)
            || (p + q - 1) / page_size_ >= width)
            return false;
        // Keys and reuse lengths belong to physical blocks. Each block can
        // contribute several consecutive entries to the kernel page table.
        const int pages_per_block = block / page_size_;
        const int history_pages   = (p - shared) / page_size_;
        const int prefix_pages    = p / page_size_;
        const int full_pages      = (p + q) / page_size_;
        const int last_page       = (p + q - 1) / page_size_;
        std::unordered_set<int32_t> seen;
        for (int j = 0; j <= last_page; ++j) {
            const int32_t id = pages[j];
            if (id <= 0 || !seen.insert(id).second)
                return false;
            const int  idx   = j / pages_per_block;
            const bool known = keys && idx < key_count;
            Page       item{id, j, known ? keys[idx] : 0, epoch, known && j < full_pages};
            if (j >= prefix_pages) {
                if (!writers_.emplace(id, item).second)
                    return false;
            } else {
                if (j < history_pages)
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

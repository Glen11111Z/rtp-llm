#pragma once

#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheConfig.h"

namespace rtp_llm {

class BlockTreeCacheMetricsReporter;
class GroupSet;
class IBlockPool;

struct EvictionBatchResult {
    size_t required{0};
    size_t freed{0};
    bool   dropped{false};
    bool   needs_next_batch{false};
};

class OnDemandEvictionStrategy {
public:
    explicit OnDemandEvictionStrategy(const BlockTreeCacheMetricsReporter& metrics): metrics_(metrics) {}
    void finishBatchDrop(Tier tier, const GroupSet& group_set, const EvictionBatchResult& result) const;

private:
    const BlockTreeCacheMetricsReporter& metrics_;
};

class WatermarkEvictionStrategy {
public:
    static std::unique_ptr<WatermarkEvictionStrategy> create(Tier                                 tier,
                                                             const BlockTreeCacheConfig&          config,
                                                             size_t                               group_set_count,
                                                             const BlockTreeCacheMetricsReporter& metrics);
    WatermarkEvictionStrategy(Tier                                 source,
                              Tier                                 target,
                              EvictionBatchLimits                  limits,
                              size_t                               group_set_count,
                              const BlockTreeCacheMetricsReporter& metrics);
    Tier targetTier() const {
        return target_;
    }
    size_t nextGroupSetId() const {
        return next_evict_group_set_id_;
    }

    using Clock = std::chrono::steady_clock;
    size_t                           evictionBatchSize(size_t required) const;
    void                             recordAdmission(const GroupSet& group_set, size_t count);
    std::optional<Clock::time_point> nextAdmissionTime() const;
    size_t computeWatermarkEvictCount(const GroupSet&                                group_set,
                                      const std::unordered_map<IBlockPool*, size_t>& pending_release_counts);
    size_t watermarkDeviceMember(size_t group_set_id) const {
        return watermark_rounds_[group_set_id].device_member;
    }
    bool   finishBatchDrop(const GroupSet& group_set, const EvictionBatchResult& result);
    bool   startWatermark(size_t group_set_id, std::optional<TierWatermark> watermark);
    bool   waitingForBandwidth(size_t group_set_id) const {
        return watermark_rounds_[group_set_id].waiting_for_bandwidth;
    }
    void   stopWatermark(size_t group_set_id);
    size_t transferBatchSize(const GroupSet& group_set, size_t required, bool& waiting_for_budget);
    size_t transferBatchSizeAfterDrop(const GroupSet&            group_set,
                                      size_t                     batch_limit,
                                      const EvictionBatchResult& drop_result,
                                      bool                       waiting_for_budget);
    void   finishTransferBatchScheduling(const GroupSet& group_set, size_t scheduled_count);
    void   finishTransferRound(const GroupSet& group_set);
    void updatePending(const GroupSet& group_set, size_t descriptor_count, bool reserve);

private:
    struct WatermarkEvictionRound {
        std::optional<TierWatermark> watermark;
        size_t                       required_count{0};
        size_t                       device_member{0};
        size_t                       scheduled_count{0};
        size_t                       pending_count{0};
        bool                         freed_blocks_while_waiting{false};
        bool                         waiting_for_bandwidth{false};
    };

    void   finishWatermarkRound(const GroupSet& group_set);

    const BlockTreeCacheMetricsReporter& metrics_;
    const Tier                          source_;
    const Tier                          target_;
    EvictionBatchLimits                 limits_;
    std::vector<WatermarkEvictionRound> watermark_rounds_;

    unsigned __int128 pending_bytes_{0};
    Clock::time_point next_admission_{};

    size_t            next_evict_group_set_id_{0};
    std::vector<bool> watermark_triggered_;
};

}  // namespace rtp_llm

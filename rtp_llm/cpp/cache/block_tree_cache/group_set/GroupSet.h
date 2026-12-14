#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheLayout.h"
#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSetResource.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DeviceBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/DiskBlockPool.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/HostBlockPool.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"

namespace rtp_llm {

struct TreeNode;

struct MultiNodeResource {
    size_t                                                       group_set_id{0};
    Tier                                                         tier{Tier::DEVICE};
    std::vector<std::pair<TreeNode*, std::vector<BlockIdxType>>> node_blocks;
    // Canonical path position of node_blocks.front(). Non-zero when the matched
    // segment is a suffix (batch-private overlay) rather than the path head.
    size_t start_index{0};
};

class MatchValidator {
public:
    virtual ~MatchValidator()                               = default;
    virtual bool validate(const GroupSetResource& resource) = 0;
};

class GroupSet {
public:
    GroupSet(std::vector<DeviceBlockPoolPtr> device_pools,
             std::shared_ptr<HostBlockPool>  host_pool,
             DiskBlockPoolPtr                disk_pool);

    virtual ~GroupSet() = default;

    using Members = std::vector<std::pair<GroupBase, std::vector<int>>>;

    void initialize(size_t                         group_set_id,
                    Members                        members,
                    BackingLayout                  backing_layout,
                    std::optional<BlockWriteBytes> block_write_bytes);

    size_t groupSetId() const {
        return group_set_id_;
    }
    const std::vector<std::string>& groupTags() const {
        return group_tags_;
    }
    const Members& members() const {
        return members_;
    }
    size_t payloadBytes() const {
        return payload_bytes_;
    }
    size_t blockWriteBytes(Tier target) const {
        return target == Tier::HOST ? block_write_bytes_.host : target == Tier::DISK ? block_write_bytes_.disk : 0;
    }
    bool usesPhysicalPayloadGeometry() const {
        return uses_physical_payload_geometry_;
    }
    // Storage adds a per-backing footer after the physical payload.
    size_t storageBytes() const {
        return storage_bytes_;
    }
    // Local aligned record length, including the CRC footer when enabled.
    size_t diskTransferBytes() const {
        return disk_transfer_bytes_;
    }
    bool usesCopyWorkspace() const {
        return enable_crc_ || copy_backend_ != DeviceCopyBackend::Auto;
    }
    DeviceCopyBackend copyBackend() const {
        return copy_backend_;
    }
    bool crcEnabled() const {
        return enable_crc_;
    }
    CacheGroupType groupType() const {
        return members_.front().first.policy.group_type;
    }
    virtual std::unique_ptr<MatchValidator> createMatchValidator() = 0;

    virtual size_t computeReuseBlockCount(size_t matched_block_count) const = 0;

    const std::vector<DeviceBlockPoolPtr>& devicePools() const {
        return device_pools_;
    }
    const std::shared_ptr<HostBlockPool>& hostPool() const {
        return host_pool_;
    }
    const std::shared_ptr<DiskBlockPool>& diskPool() const {
        return disk_pool_;
    }

    IBlockPool* hostOrDiskPool(Tier tier) const;

    void referenceBlocks(const MultiNodeResource& resource) const;
    void unreferenceBlocks(const MultiNodeResource& resource) const;
    void referenceBlocks(const MultiNodeResource& resource, BlockTreeRefType ref_type) const;
    void unreferenceBlocks(const MultiNodeResource& resource, BlockTreeRefType ref_type) const;
    void unreferenceBlocks(Tier tier, const BlockIdList& blocks, BlockTreeRefType ref_type) const;

private:
    std::vector<DeviceBlockPoolPtr>      device_pools_;
    std::shared_ptr<HostBlockPool>       host_pool_;
    std::shared_ptr<DiskBlockPool>       disk_pool_;
    size_t                               group_set_id_{0};
    Members                              members_;
    std::vector<std::string>             group_tags_;
    size_t                               payload_bytes_{0};
    BlockWriteBytes                      block_write_bytes_;
    size_t                               storage_bytes_{0};
    size_t                               disk_transfer_bytes_{0};
    DeviceCopyBackend                    copy_backend_{DeviceCopyBackend::Auto};
    bool                                 enable_crc_{false};
    bool                                 uses_physical_payload_geometry_{false};
};

using GroupSetPtr = std::shared_ptr<GroupSet>;

void appendBlocks(std::vector<MultiNodeResource>& resources, size_t group_set_id, Tier tier, const BlockIdList& blocks);

void referenceBlocks(const std::vector<GroupSetPtr>& group_sets, const std::vector<MultiNodeResource>& resources);
void unreferenceBlocks(const std::vector<GroupSetPtr>& group_sets, const std::vector<MultiNodeResource>& resources);
void referenceBlocks(const std::vector<GroupSetPtr>&       group_sets,
                     const std::vector<MultiNodeResource>& resources,
                     BlockTreeRefType                      ref_type);
void unreferenceBlocks(const std::vector<GroupSetPtr>&       group_sets,
                       const std::vector<MultiNodeResource>& resources,
                       BlockTreeRefType                      ref_type);

}  // namespace rtp_llm

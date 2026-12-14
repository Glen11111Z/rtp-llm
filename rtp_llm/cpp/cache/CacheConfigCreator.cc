#include "rtp_llm/cpp/cache/CacheConfigCreator.h"

#include <set>
#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <cstring>

#include "rtp_llm/cpp/cache/CacheTier.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/KVCacheSpec.h"
#include "rtp_llm/cpp/cache/KVCacheSpecDesc.h"
#include "rtp_llm/cpp/cache/MemoryEvaluationHelper.h"
#include "rtp_llm/cpp/config/RankLayout.h"
#include "rtp_llm/cpp/config/StageLayerRange.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheLayout.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace rtp_llm {

namespace {

// Byte widths for GPU-resident metadata allocated by Python OffloadRuntime
// (rtp_llm/models_py/modules/offload/runtime.py). Keep in lockstep with runtime tensors.
constexpr size_t kOffloadHostMapBytesPerRow         = sizeof(int32_t);
constexpr size_t kOffloadGenerationBytesPerBlock    = sizeof(int64_t);
constexpr size_t kOffloadResidentMetaBytesPerRow    = sizeof(int32_t) + 2 * sizeof(int64_t);
constexpr size_t kOffloadSelectedScratchBytesPerRow = 3 * sizeof(int32_t);
constexpr size_t kOffloadRequestMetaBytesPerRequest = 6 * sizeof(int64_t) + 3 * sizeof(int32_t);
constexpr size_t kOffloadRuntimeScalarBytes         = 36;
constexpr size_t kOffloadWriteIndexBytesPerRow      = 3 * sizeof(int32_t);

void validateOffloadPolicy(const KVCacheConfig& config) {
    const auto& policy = config.sparse_kv_offload_policy;
    RTP_LLM_CHECK_WITH_INFO(policy == "shared_rr" || policy == "rr" || policy == "lru",
                            "sparse_kv_offload_policy must be shared_rr, rr, or lru, got '%s'",
                            policy.c_str());
    const int64_t denom = config.sparse_kv_offload_hbm_share_denominator;
    RTP_LLM_CHECK_WITH_INFO(denom >= 0 && denom != 1 && denom <= std::numeric_limits<uint32_t>::max(),
                            "sparse_kv_offload_hbm_share_denominator must be 0 or in [2, UINT32_MAX], got %ld",
                            denom);
}

// Kernel blocks feeding a compressed (OpaqueKV) pool must be a whole number of
// 128-token units: 128 is the HCA compression unit and also FlashMLA's block
// quantum. Divisibility alone (the generic check) is not enough -- a 64-token
// kernel block passes it and then produces a partial compression unit.
constexpr uint32_t kCompressedKernelSeqSizeAlignment = 128;

bool blockNumFitsBudget(uint32_t block_num, size_t total_budget_bytes, const KVCacheBlockBudget& budget) {
    if (budget.explicit_pool_reserve_bytes > total_budget_bytes) {
        return false;
    }

    size_t remaining = total_budget_bytes - budget.explicit_pool_reserve_bytes;
    for (const auto& [weight, stride] : budget.pool_stride_bytes_by_weight) {
        const auto usable = CacheConfig::weightedUsableBlocks(block_num, weight, budget.max_pool_weight);
        if (usable != 0 && stride > remaining / usable) {
            return false;
        }
        remaining -= usable * stride;
    }
    if (budget.paged_block_bytes > 0) {
        if (static_cast<size_t>(block_num) > remaining / budget.paged_block_bytes) {
            return false;
        }
        remaining -= static_cast<size_t>(block_num) * budget.paged_block_bytes;
    }

    // Main #1574 keeps SWA pool blocks at the same baseline count (tail
    // retention is a runtime concern), so no SWA downsampling here.
    return budget.swa_block_bytes == 0 || static_cast<size_t>(block_num) <= remaining / budget.swa_block_bytes;
}

void addBudgetBytes(size_t& total, size_t bytes, size_t count = 1) {
    RTP_LLM_CHECK_WITH_INFO(count == 0 || bytes <= (std::numeric_limits<size_t>::max() - total) / count,
                            "kv cache budget overflow: current=%zu bytes=%zu count=%zu",
                            total,
                            bytes,
                            count);
    total += bytes * count;
}

KVCacheBlockBudget blockBudgetForConfig(const CacheConfig& config) {
    KVCacheBlockBudget budget;
    budget.max_baseline_block_num = config.maxBaselineBlockNum();
    budget.max_pool_weight        = config.maxLocalDevicePoolWeight();
    addBudgetBytes(budget.explicit_pool_reserve_bytes, config.linear_replay.reserve_bytes);
    std::map<const CacheConfig::PoolConfig*, size_t> device_pool_strides;
    for (const GroupBase& group : config.groups()) {
        const auto group_bytes = config.blockSizeBytesForGroup(group.tag);
        if (const auto* pool_config = CacheConfig::findPoolConfig(config.tier_pools, Tier::DEVICE, group.tag)) {
            auto& stride = device_pool_strides[pool_config];
            stride       = std::max(stride, group_bytes);
            continue;
        }
        const auto& policy = group.policy;
        if (policy.explicit_block_num > 0) {
            if (policy.charge_to_paged_budget) {
                addBudgetBytes(budget.explicit_pool_reserve_bytes, group_bytes, policy.explicit_block_num);
            }
            continue;
        }
        switch (policy.group_type) {
            case CacheGroupType::FULL:
            case CacheGroupType::LINEAR:
                addBudgetBytes(budget.paged_block_bytes, group_bytes, config.blockWeight(group.tag));
                break;
            case CacheGroupType::SWA:
                addBudgetBytes(budget.swa_block_bytes, group_bytes, config.blockWeight(group.tag));
                break;
        }
    }
    for (const auto& [pool_config, stride] : device_pool_strides) {
        if (stride == 0) {
            continue;
        }
        addBudgetBytes(budget.explicit_pool_reserve_bytes, stride);
        addBudgetBytes(budget.pool_stride_bytes_by_weight[pool_config->weight], stride);
    }
    return budget;
}

void resolveTierPools(CacheConfig& config, Tier tier, const std::string& json) {
    std::map<std::string, std::vector<std::string>> members_by_tag;
    std::map<std::string, std::string>              inherited_weight_source_by_tag;
    if (tier == Tier::DEVICE) {
        for (const GroupBase& group : config.groups()) {
            if (group.policy.memory_placement == CacheMemoryPlacement::DEVICE && !group.policy.explicit_block_num) {
                members_by_tag.emplace(group.tag, std::vector<std::string>{group.tag});
                if (group.model_id > 0 && group.spec) {
                    inherited_weight_source_by_tag.emplace(group.tag, group.spec->tag);
                }
            }
        }
    } else {
        std::vector<std::vector<std::string>> records;
        RTP_LLM_CHECK_WITH_INFO(buildBlockTreeGroupMembers(config, records), "invalid %s layout", tierName(tier));
        for (auto& members : records) {
            const std::string tag = members.size() == 1 ?
                                        members.front() :
                                        metricCacheGroupTypeName(config.group(members.front()).policy.group_type);
            RTP_LLM_CHECK_WITH_INFO(members_by_tag.emplace(tag, std::move(members)).second,
                                    "duplicate packed %s group tag '%s'",
                                    tierName(tier),
                                    tag.c_str());
        }
    }
    auto pool_configs = CacheConfig::parseTierPools(tier, json, members_by_tag, inherited_weight_source_by_tag);
    std::map<std::string, std::string> lower_pool_names_by_upper_pool_name;
    for (const auto& pool_config : pool_configs) {
        if (tier == Tier::DEVICE && pool_config.group_tags.size() > 1) {
            RTP_LLM_CHECK_WITH_INFO(
                std::find(config.groupTags().begin(), config.groupTags().end(), pool_config.pool_name)
                    == config.groupTags().end(),
                "shared DEVICE pool name conflicts with model group %s",
                pool_config.pool_name.c_str());
        } else if (tier == Tier::HOST || tier == Tier::DISK) {
            const Tier upper_tier = tier == Tier::HOST ? Tier::DEVICE : Tier::HOST;
            for (const auto& tag : pool_config.group_tags) {
                const auto& upper_pool_name = config.poolName(upper_tier, tag);
                const auto [it, inserted] =
                    lower_pool_names_by_upper_pool_name.emplace(upper_pool_name, pool_config.pool_name);
                RTP_LLM_CHECK_WITH_INFO(inserted || it->second == pool_config.pool_name,
                                        "%s pool '%s' is split across %s pools '%s' and '%s' (group '%s')",
                                        tierName(upper_tier),
                                        upper_pool_name.c_str(),
                                        tierName(tier),
                                        it->second.c_str(),
                                        pool_config.pool_name.c_str(),
                                        tag.c_str());
            }
        }
    }
    config.tier_pools.emplace(tier, std::move(pool_configs));
}

std::pair<uint32_t, uint32_t> resolveSeqSizes(const ModelConfig& model_config, const KVCacheConfig& kv_cache_config) {
    RTP_LLM_CHECK_WITH_INFO(kv_cache_config.seq_size_per_block >= 0 && kv_cache_config.kernel_seq_size_per_block >= 0,
                            "cache block spans must be non-negative before resolution");
    const auto& attention = model_config.attn_config;
    RTP_LLM_CHECK_WITH_INFO(attention.tokens_per_block <= std::numeric_limits<uint32_t>::max()
                                && attention.kernel_tokens_per_block <= std::numeric_limits<uint32_t>::max(),
                            "model cache block spans exceed uint32 range");
    // Model construction has already applied CLI values and model-specific defaults.
    // Raw KVCacheConfig is a fallback for callers without resolved model geometry.
    // This is the base cache-key span (tokens/key block), before per-group projection.
    const auto physical_tokens_per_block = static_cast<uint32_t>(
        attention.tokens_per_block > 0 ? attention.tokens_per_block : kv_cache_config.seq_size_per_block);
    const auto kernel_tokens_per_block = static_cast<uint32_t>(
        attention.kernel_tokens_per_block > 0         ? attention.kernel_tokens_per_block :
        kv_cache_config.kernel_seq_size_per_block > 0 ? kv_cache_config.kernel_seq_size_per_block :
                                                        physical_tokens_per_block);
    RTP_LLM_CHECK_WITH_INFO(physical_tokens_per_block > 0, "cache-key span in tokens must be > 0");
    RTP_LLM_CHECK_WITH_INFO(kernel_tokens_per_block > 0, "cache kernel_seq_size_per_block must be > 0");
    RTP_LLM_CHECK_WITH_INFO(physical_tokens_per_block >= kernel_tokens_per_block
                                && physical_tokens_per_block % kernel_tokens_per_block == 0,
                            "cache seq_size_per_block=%u must be >= kernel_seq_size_per_block=%u and divisible by it",
                            physical_tokens_per_block,
                            kernel_tokens_per_block);
    return {physical_tokens_per_block, kernel_tokens_per_block};
}

void validateAttentionMetadata(const ModelConfig& model_config) {
    const auto& types = model_config.hybrid_attention_config.hybrid_attention_types;
    // Linear model weight loading also needs metadata for FULL-only MTP layers.
    if (types.empty() && model_config.linear_attention_config.linear_num_value_heads == 0) {
        for (const auto& descs : model_config.kv_cache_spec_descs) {
            for (const auto& desc : descs) {
                RTP_LLM_CHECK_WITH_INFO(
                    desc.cache_type != KVCacheSpecType::LinearAttention,
                    "linear attention cache requires attention metadata and linear model dimensions");
            }
        }
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(types.size() == static_cast<size_t>(model_config.num_layers),
                            "hybrid_attention_types size %zu != num_layers %ld",
                            types.size(),
                            model_config.num_layers);
    for (size_t layer_id = 0; layer_id < types.size(); ++layer_id) {
        const bool  expects_linear = types[layer_id] == HybridAttentionType::LINEAR;
        const auto& descs          = model_config.kv_cache_spec_descs[layer_id];
        const bool  is_linear      = std::any_of(descs.begin(), descs.end(), [](const KVCacheSpecDesc& desc) {
            return desc.cache_type == KVCacheSpecType::LinearAttention;
        });
        RTP_LLM_CHECK_WITH_INFO(expects_linear == is_linear,
                                "hybrid layer %zu attention type does not match cache descriptor type",
                                layer_id);
    }
}

SpecBuildContext makeSpecBuildContext(const ModelConfig&       model_config,
                                      const ParallelismConfig& parallelism_config,
                                      uint32_t                 seq_size_per_block,
                                      uint32_t                 kernel_tokens_per_block,
                                      int                      gen_num_per_cycle) {
    RTP_LLM_CHECK_WITH_INFO(
        gen_num_per_cycle >= 0, "cache config requires non-negative gen_num_per_cycle, got %d", gen_num_per_cycle);
    SpecBuildContext ctx;
    ctx.dtype                   = MemoryEvaluationHelper::getDataTypeForCache(model_config);
    ctx.seq_size_per_block      = seq_size_per_block;
    ctx.kernel_tokens_per_block = kernel_tokens_per_block;
    ctx.attn_config             = &model_config.attn_config;
    ctx.linear_attention_config = &model_config.linear_attention_config;
    ctx.parallelism_config      = &parallelism_config;
    ctx.gen_num_per_cycle       = static_cast<uint32_t>(gen_num_per_cycle);
    return ctx;
}

void validateDescs(const ModelConfig& model_config, uint32_t kernel_tokens_per_block) {
    RTP_LLM_CHECK_WITH_INFO(model_config.num_layers > 0 && model_config.num_layers <= std::numeric_limits<int>::max(),
                            "cache config requires a positive layer count within int range");
    RTP_LLM_CHECK_WITH_INFO(model_config.kv_cache_spec_descs.size() == static_cast<size_t>(model_config.num_layers),
                            "cache config requires layer-wise kv_cache_spec_descs for every layer, got %zu/%ld",
                            model_config.kv_cache_spec_descs.size(),
                            model_config.num_layers);
    for (int64_t layer_id = 0; layer_id < model_config.num_layers; ++layer_id) {
        const auto& descs = model_config.kv_cache_spec_descs[static_cast<size_t>(layer_id)];
        RTP_LLM_CHECK_WITH_INFO(!descs.empty(), "cache config layer %ld has no descs", layer_id);
        for (const auto& desc : descs) {
            if (desc.entry_count_mode == OpaqueBlockEntryCountMode::KERNEL_BLOCK_COMPRESSED) {
                RTP_LLM_CHECK_WITH_INFO(desc.compression_ratio > 0,
                                        "desc tag=%s has invalid compression_ratio=%u",
                                        desc.tag.c_str(),
                                        desc.compression_ratio);
                RTP_LLM_CHECK_WITH_INFO(kernel_tokens_per_block % desc.compression_ratio == 0,
                                        "desc tag=%s compression_ratio=%u must divide kernel block %u",
                                        desc.tag.c_str(),
                                        desc.compression_ratio,
                                        kernel_tokens_per_block);
                if (desc.compression_ratio > 1) {
                    RTP_LLM_CHECK_WITH_INFO(
                        kernel_tokens_per_block >= kCompressedKernelSeqSizeAlignment
                            && kernel_tokens_per_block % kCompressedKernelSeqSizeAlignment == 0,
                        "desc tag=%s kernel_seq_size_per_block=%u must be a positive multiple of alignment=%u",
                        desc.tag.c_str(),
                        kernel_tokens_per_block,
                        kCompressedKernelSeqSizeAlignment);
                }
            }
            if (desc.entry_count_mode == OpaqueBlockEntryCountMode::STATE_RING) {
                RTP_LLM_CHECK_WITH_INFO(desc.compression_ratio > 0,
                                        "state ring desc tag=%s requires positive compression_ratio",
                                        desc.tag.c_str());
            }
        }
    }
}

CacheGroupPolicy makeGroupPolicy(const KVCacheSpecDesc& desc, int sliding_window) {
    auto policy = SpecBuilder::groupPolicy(desc);
    checkGroupResidencyBudget(policy, desc.tag);
    if (policy.group_type == CacheGroupType::SWA) {
        RTP_LLM_CHECK_WITH_INFO(
            sliding_window >= 0, "SWA tag=%s has negative sliding window=%d", desc.tag.c_str(), sliding_window);
        policy.sliding_window_size = sliding_window;
    }
    return policy;
}

struct ModuleLayout {
    CacheConfig            config;
    std::vector<GroupBase> groups;
    std::vector<LayerBase> layers;
};

void populateGroups(ModuleLayout&           layout,
                    const ModelConfig&      model_config,
                    const KVCacheConfig&    kv_cache_config,
                    const SpecBuildContext& ctx,
                    const StageLayerRange&  range) {
    const auto&                                                layer_descs = model_config.kv_cache_spec_descs;
    std::map<std::string, std::set<std::pair<bool, uint32_t>>> runtime_groups;
    std::map<std::string, size_t>                              group_ids;
    auto&                         groups = layout.groups;
    auto&                         layers = layout.layers;

    const auto   tp_size        = ctx.parallelism_config->tp_size;
    const size_t sharded_stride = layout.config.local_kv_cache_sharded && tp_size > 1 ?
                                      CPSlotMapper::virtualBlockSize(tp_size, layout.config.seq_size_per_block) :
                                      0;
    layers.reserve(range.size);
    for (size_t layer_id = 0; layer_id < layer_descs.size(); ++layer_id) {
        const bool is_local = layer_id >= range.begin && layer_id < range.end();
        if (is_local) {
            layers.push_back({static_cast<int>(layer_id - range.begin), {}});
        }
        for (const auto& desc : layer_descs[layer_id]) {
            const auto spec = SpecBuilder::build(desc, ctx);
            if (sharded_stride != 0) {
                spec->cache_key_token_stride = sharded_stride;
            }
            const auto policy   = makeGroupPolicy(desc, model_config.attn_config.sliding_window);
            auto [it, inserted] = group_ids.try_emplace(desc.tag, groups.size());
            if (inserted) {
                groups.push_back({desc.tag, spec, policy});
            } else {
                const auto& group = groups[it->second];
                RTP_LLM_CHECK_WITH_INFO(group.spec->fingerprint() == spec->fingerprint(),
                                        "cache tag=%s has multiple physical prototypes",
                                        desc.tag.c_str());
                RTP_LLM_CHECK_WITH_INFO(CacheConfig::samePolicy(group.policy, policy),
                                        "cache tag=%s has inconsistent policy",
                                        desc.tag.c_str());
            }
            const bool opaque = spec->type == KVCacheSpecType::OpaqueKV || spec->type == KVCacheSpecType::OpaqueState;
            layout.config.disable_decode_first_malloc_device_reuse |= opaque;
            if (is_local) {
                layout.config.use_typed_cache_regions |= opaque;
                layout.config.use_opaque_kv_cache_store |= opaque;
                layout.config.is_sparse |= spec->type == KVCacheSpecType::OpaqueKV;
                layers.back().group_tags.push_back(desc.tag);
            }
            if (is_local && policy.offload.enabled) {
                const auto group = desc.offload ? desc.offload->runtime_group : std::nullopt;
                runtime_groups[desc.tag].emplace(group.has_value(), group.value_or(layer_id));
            }
        }
    }
    for (const auto& [tag, runtimes] : runtime_groups) {
        layout.config.offload_runtime_counts[tag] = runtimes.size();
    }
    for (auto& group : groups) {
        const uint32_t override_blocks =
            group.policy.group_type == CacheGroupType::LINEAR ? kv_cache_config.linear_pool_blocks :
            group.policy.group_type == CacheGroupType::SWA    ? kv_cache_config.swa_pool_blocks :
                                                                0;
        RTP_LLM_CHECK_WITH_INFO(override_blocks != 1
                                    && override_blocks <= static_cast<uint32_t>(std::numeric_limits<int>::max()),
                                "pool blocks for tag=%s must be 0 or in [2, INT_MAX]",
                                group.tag.c_str());
        if (override_blocks > 0 && group.policy.explicit_block_num == 0) {
            group.policy.explicit_block_num     = override_blocks;
            group.policy.charge_to_paged_budget = group.policy.memory_placement == CacheMemoryPlacement::DEVICE;
        }
    }
}

ModuleLayout createBasicConfig(const ModelConfig&       model_config,
                               const ParallelismConfig& parallelism_config,
                               const KVCacheConfig&     kv_cache_config,
                               int                      gen_num_per_cycle,
                               const StageLayerRange&   range) {
    const auto [seq_size, kernel_seq_size] = resolveSeqSizes(model_config, kv_cache_config);
    validateDescs(model_config, kernel_seq_size);
    validateAttentionMetadata(model_config);
    const auto ctx =
        makeSpecBuildContext(model_config, parallelism_config, seq_size, kernel_seq_size, gen_num_per_cycle);
    ModuleLayout layout;
    auto&        config            = layout.config;
    config.dtype                   = ctx.dtype;
    config.layer_num               = range.size;
    config.cache_min_replay_tokens = std::max(1, model_config.cache_min_replay_tokens);
    config.cache_key_hash_seed     = model_config.cache_key_hash_seed;

    const auto& cp                = parallelism_config.prefill_cp_config;
    config.local_kv_cache_sharded = parallelism_config.tp_size > 1
                                    && (model_config.use_page_rr_kv_cache
                                        || (cp.kv_cache_sharded && (cp.is_enabled() || cp.is_prefill_enabled())
                                            && parallelism_config.role_type != RoleType::DECODE));
    RTP_LLM_CHECK_WITH_INFO(!config.local_kv_cache_sharded || cp.kv_cache_sharded,
                            "local PageRR allocation requires kv_cache_sharded transport metadata");

    config.seq_size_per_block = seq_size;
    config.use_mla            = model_config.attn_config.use_mla;
    config.is_sparse          = model_config.attn_config.is_sparse;
    populateGroups(layout, model_config, kv_cache_config, ctx, range);
    RTP_LLM_CHECK_WITH_INFO(kv_cache_config.reuse_cache_tail_blocks > 0, "reuse_cache_tail_blocks must be positive");
    config.reuse_cache_tail_blocks = kv_cache_config.reuse_cache_tail_blocks;
    if (!kv_cache_config.enable_linear_cache_reclaim) {
        return layout;
    }
    const auto& groups     = layout.groups;
    const bool  has_linear = std::any_of(groups.begin(), groups.end(), [](const GroupBase& group) {
        return group.policy.group_type == CacheGroupType::LINEAR;
    });
    // Target and draft models share KVCacheConfig. A FULL-only draft has no
    // recurrent state to reclaim and must not inherit the target capability.
    if (!has_linear) {
        return layout;
    }
    RTP_LLM_CHECK_WITH_INFO(model_config.linear_attention_config.supports_history_state_reclaim,
                            "enable_linear_cache_reclaim requires model supports_history_state_reclaim");
    for (const auto& group : groups) {
        if (group.policy.group_type == CacheGroupType::LINEAR) {
            RTP_LLM_CHECK_WITH_INFO(
                group.seqSizePerBlock() == config.seq_size_per_block,
                "enable_linear_cache_reclaim requires LINEAR physical block size to match the base block size: "
                "tag=%s group_span=%zu base_span=%zu",
                group.tag.c_str(),
                group.seqSizePerBlock(),
                config.seq_size_per_block);
        }
    }
    RTP_LLM_CHECK_WITH_INFO(!parallelism_config.prefill_cp_config.kv_cache_sharded,
                            "enable_linear_cache_reclaim does not support CP-sharded KV cache");
    config.enable_linear_cache_reclaim = true;
    return layout;
}

}  // namespace

uint32_t maxKVCacheBlockNumForBudget(size_t total_budget_bytes, const KVCacheBlockBudget& budget) {
    if (!budget.paged_block_bytes && !budget.swa_block_bytes && budget.pool_stride_bytes_by_weight.empty()) {
        return budget.explicit_pool_reserve_bytes <= total_budget_bytes ? 1u : 0u;
    }

    uint32_t low  = 0;
    uint32_t high = budget.max_baseline_block_num;
    while (low < high) {
        const uint32_t mid = low + static_cast<uint32_t>((static_cast<uint64_t>(high) - low + 1) / 2);
        if (blockNumFitsBudget(mid, total_budget_bytes, budget)) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    return low;
}

// Maximize host blocks with at least two HBM blocks, then spend the remaining
// GPU budget on HBM blocks.
std::pair<uint32_t, uint32_t> solveTieredCacheCapacity(const TieredCacheBudget& budget) {
    if (budget.offload_block_bytes == 0) {
        throw std::invalid_argument("invalid sparse KV offload block size");
    }
    constexpr uint32_t min_hbm = 2;
    if (min_hbm > budget.max_blocks) {
        throw std::invalid_argument("sparse KV offload requires at least two HBM blocks, including sentinel 0");
    }
    if (budget.offload_block_bytes > std::numeric_limits<size_t>::max() - budget.common_gpu_block_bytes
        || budget.common_gpu_block_bytes > std::numeric_limits<size_t>::max() - budget.host_gpu_metadata_bytes) {
        throw std::invalid_argument("sparse KV offload per-block GPU byte overflow");
    }
    const size_t gpu_per_hbm  = budget.offload_block_bytes + budget.common_gpu_block_bytes;
    const size_t gpu_per_host = budget.common_gpu_block_bytes + budget.host_gpu_metadata_bytes;
    if (budget.fixed_gpu_bytes > budget.gpu_bytes
        || min_hbm > (budget.gpu_bytes - budget.fixed_gpu_bytes) / gpu_per_hbm) {
        throw std::invalid_argument("GPU budget cannot hold sparse KV offload fixed storage and two HBM blocks");
    }
    size_t remaining_gpu = budget.gpu_bytes - budget.fixed_gpu_bytes - static_cast<size_t>(min_hbm) * gpu_per_hbm;

    size_t max_host = std::min<size_t>(budget.host_bytes / budget.offload_block_bytes, budget.max_blocks - min_hbm);
    if (gpu_per_host > 0) {
        max_host = std::min<size_t>(max_host, remaining_gpu / gpu_per_host);
    }
    const uint32_t host = static_cast<uint32_t>(max_host);
    remaining_gpu -= static_cast<size_t>(host) * gpu_per_host;

    const uint32_t extra_hbm =
        static_cast<uint32_t>(std::min<size_t>(remaining_gpu / gpu_per_hbm, budget.max_blocks - min_hbm - host));
    return {min_hbm + extra_hbm, host};
}

CacheConfig CacheConfigCreator::createWarmupConfig(const ModelConfig&       model_config,
                                                   const ParallelismConfig& parallelism_config,
                                                   int                      gen_num_per_cycle) {
    KVCacheConfig options;
    options.seq_size_per_block        = 0;
    options.kernel_seq_size_per_block = 0;
    return createWarmupConfig(model_config, parallelism_config, options, gen_num_per_cycle);
}

CacheConfig CacheConfigCreator::createMainModelCacheConfig(const ModelConfig&       model_config,
                                                           const ParallelismConfig& parallelism_config,
                                                           const KVCacheConfig&     kv_cache_config,
                                                           int                      gen_num_per_cycle) {
    // Every stage carries the full main topology with global layer ids
    // [0, num_layers); the stage window is expressed by global_layer_begin /
    // stage_layer_count instead of slicing the layer table.
    const StageLayerRange full_range{0, static_cast<uint32_t>(model_config.num_layers)};
    auto target = createBasicConfig(model_config, parallelism_config, kv_cache_config, gen_num_per_cycle, full_range);
    target.config.setOwnedTopology(std::move(target.groups), std::move(target.layers));
    return std::move(target.config);
}

CacheConfig CacheConfigCreator::createWarmupConfig(const ModelConfig&       model_config,
                                                   const ParallelismConfig& parallelism_config,
                                                   const KVCacheConfig&     kv_cache_config,
                                                   int                      gen_num_per_cycle) {
    auto config = createMainModelCacheConfig(model_config, parallelism_config, kv_cache_config, gen_num_per_cycle);
    const auto main_range = stageLayerRange(parallelism_config, parallelism_config.pp_rank, model_config.num_layers);
    config.global_layer_begin = main_range.begin;
    config.stage_layer_count  = main_range.size;
    // Offload warmup exercises one Host block in addition to the two HBM blocks.
    const uint32_t blocks = kv_cache_config.enable_sparse_kv_offload ? 3 : 2;
    config.applyGroupBlockNums(std::vector<uint32_t>(config.groups().size(), blocks));
    if (kv_cache_config.enable_sparse_kv_offload) {
        validateOffloadPolicy(kv_cache_config);
        for (const GroupBase& group : config.groups()) {
            if (group.policy.offload.enabled) {
                RTP_LLM_CHECK_WITH_INFO(group.policy.offload.max_selected_rows > 0,
                                        "offload warmup requires a positive selection for tag=%s",
                                        group.tag.c_str());
                config.tiered_cache_configs.emplace(
                    group.tag,
                    TieredCacheConfig{
                        blocks,
                        2,
                        group.policy.offload.max_selected_rows,
                        static_cast<uint32_t>(kv_cache_config.sparse_kv_offload_hbm_share_denominator)});
            }
        }
        RTP_LLM_CHECK_WITH_INFO(!config.tiered_cache_configs.empty(),
                                "offload warmup requires at least one declared offload group");
    }
    return config;
}

CacheConfig CacheConfigCreator::createConfig(const ModelConfig&                               model_config,
                                             const ParallelismConfig&                         parallelism_config,
                                             const KVCacheConfig&                             kv_cache_config,
                                             const std::optional<SpeculativeExecutionConfig>& sp_config,
                                             const ModelConfig*                               draft_model_config,
                                             bool                                             is_mtp,
                                             bool                                             is_eagle) {
    RTP_LLM_CHECK_WITH_INFO(draft_model_config == nullptr || sp_config.has_value(),
                            "draft cache configuration requires speculative execution configuration");
    RTP_LLM_CHECK_WITH_INFO(
        draft_model_config == nullptr
            || (sp_config->gen_num_per_cycle >= 0 && sp_config->gen_num_per_cycle <= std::numeric_limits<int>::max()),
        "draft proposal token count must fit a non-negative int");
    const int gen_num_per_cycle = draft_model_config != nullptr ? sp_config->gen_num_per_cycle : 0;
    auto      config = createMainModelCacheConfig(model_config, parallelism_config, kv_cache_config, gen_num_per_cycle);
    if (draft_model_config != nullptr) {
        const StageLayerRange draft_range{0, static_cast<uint32_t>(draft_model_config->num_layers)};
        auto                  draft =
            createBasicConfig(*draft_model_config, parallelism_config, kv_cache_config, gen_num_per_cycle, draft_range);
        // DSpARK/DFlash are single multi-layer block-draft models; gamma is
        // the proposal width, not a count of independent one-layer modules.
        int num_mtp_modules = is_mtp && !is_eagle && !isBlockDraftType(sp_config->type) ? gen_num_per_cycle : 1;
        RTP_LLM_CHECK_WITH_INFO(num_mtp_modules > 0, "draft cache configuration requires at least one module");
        RTP_LLM_CHECK_WITH_INFO(config.seq_size_per_block == draft.config.seq_size_per_block,
                                "target and MTP must use the same cache-key block span");
        RTP_LLM_CHECK_WITH_INFO(config.local_kv_cache_sharded == draft.config.local_kv_cache_sharded,
                                "target and MTP must use the same local KV cache layout");
        config.disable_decode_first_malloc_device_reuse |= draft.config.disable_decode_first_malloc_device_reuse;
        config.use_typed_cache_regions |= draft.config.use_typed_cache_regions;
        for (int slot = 0; slot < num_mtp_modules; ++slot) {
            const size_t model_id = config.moduleCount();
            config.addDraftTopology(draft.groups, draft.layers);
            const auto prefix = "mtp." + std::to_string(model_id) + ".";
            for (const auto& [tag, count] : draft.config.offload_runtime_counts) {
                config.offload_runtime_counts[prefix + tag] = count;
            }
        }
    }
    // PP layer window: main slice of this stage, extended past mainLayerNum()
    // by the stage that owns the draft modules (last PP stage; with
    // pp_size == 1 both PD roles run the draft model).
    const auto layout     = RankLayout::fromParallelismConfig(parallelism_config);
    const auto owns_draft = draft_model_config != nullptr && (parallelism_config.pp_size <= 1 || layout.isLastStage());
    const auto main_range = stageLayerRange(parallelism_config, parallelism_config.pp_rank, model_config.num_layers);
    config.global_layer_begin = main_range.begin;
    config.stage_layer_count  = main_range.size + (owns_draft ? config.layer_all_num() - main_range.end() : 0);
    if (!kv_cache_config.kv_cache_pool_block_weights.empty()) {
        resolveTierPools(config, Tier::DEVICE, kv_cache_config.kv_cache_pool_block_weights);
    }
    if (kv_cache_config.enable_memory_cache) {
        resolveTierPools(config, Tier::HOST, kv_cache_config.memory_cache_pool_block_weights);
    }
    if (kv_cache_config.enable_disk_cache) {
        resolveTierPools(config, Tier::DISK, kv_cache_config.disk_cache_pool_block_weights);
    }
    return config;
}

void CacheConfigCreator::configureLinearReplay(CacheConfig&                                     config,
                                               const ModelConfig&                               model_config,
                                               const ParallelismConfig&                         parallelism_config,
                                               const RuntimeConfig&                             runtime_config,
                                               const std::optional<SpeculativeExecutionConfig>& sp_config,
                                               bool                                             is_mtp) {
    if (!runtime_config.enable_linear_replay || !is_mtp || parallelism_config.pp_size > 1
        || parallelism_config.role_type == RoleType::PREFILL || !sp_config || sp_config->gen_num_per_cycle <= 0
        || (sp_config->type != SP_TYPE_MTP && sp_config->type != SP_TYPE_EAGLE && sp_config->type != SP_TYPE_EAGLE3)) {
        return;
    }
    std::vector<std::string> group_tags;
    size_t                   layer_count = 0;
    const auto&              target      = config.moduleTopology(0);
    for (const auto& group : target.groups()) {
        if (group.policy.group_type != CacheGroupType::LINEAR || group.spec->type != KVCacheSpecType::LinearAttention
            || group.policy.memory_placement != CacheMemoryPlacement::DEVICE) {
            continue;
        }
        const auto layers = target.layerIdsForGroup(group.tag);
        if (!layers.empty()) {
            group_tags.push_back(group.tag);
            layer_count += layers.size();
        }
    }
    if (group_tags.empty()) {
        return;
    }
#if !USING_CUDA || USE_PPU
    // Replay kernels are CUDA-only; retain the normal LINEAR cache path elsewhere.
    return;
#endif
    const int64_t slot_count =
        runtime_config.use_batch_decode_scheduler ?
            std::max(runtime_config.max_generate_batch_size,
                     runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_batch_size) :
            runtime_config.max_generate_batch_size;
    RTP_LLM_CHECK_WITH_INFO(slot_count > 0 && slot_count <= std::numeric_limits<int>::max(),
                            "LINEAR replay requires a positive slot count fitting int");
    RTP_LLM_CHECK_WITH_INFO(sp_config->gen_num_per_cycle < std::numeric_limits<int>::max(),
                            "LINEAR replay verify width overflows int");
    const auto& linear = model_config.linear_attention_config;
    const auto  tp     = std::max<int64_t>(1, parallelism_config.get_attn_tp_size());
    RTP_LLM_CHECK_WITH_INFO(linear.linear_num_key_heads > 0 && linear.linear_num_value_heads > 0
                                && linear.linear_num_key_heads % tp == 0 && linear.linear_num_value_heads % tp == 0,
                            "LINEAR replay requires head counts divisible by attention TP");
    RTP_LLM_CHECK_WITH_INFO(linear.linear_conv_kernel_dim > 1, "LINEAR replay requires convolution history");
    config.linear_replay = LinearReplayPlan::create(std::move(group_tags),
                                                    slot_count,
                                                    sp_config->gen_num_per_cycle + 1,
                                                    {linear.linear_num_key_heads / tp, linear.linear_key_head_dim},
                                                    {linear.linear_num_value_heads / tp, linear.linear_value_head_dim},
                                                    linear.replay_vector_gate,
                                                    linear.conv_state_dtype,
                                                    layer_count);
}

uint32_t CacheConfigCreator::computeLocalBlockNum(const CacheConfig&                               config,
                                                  const ModelConfig&                               model_config,
                                                  const RuntimeConfig&                             runtime_config,
                                                  const KVCacheConfig&                             kv_cache_config,
                                                  const ParallelismConfig&                         parallelism_config,
                                                  const std::optional<WarmUpResult>&               warm_up_result,
                                                  const std::optional<SpeculativeExecutionConfig>& sp_config,
                                                  BlockTreeCrcWorkspacePlan*                       crc_plan) {
    if (crc_plan)
        *crc_plan = {};
    uint32_t block_num = 0;
    if (kv_cache_config.test_block_num > 0) {
        RTP_LLM_LOG_INFO("KVCacheConfig explicitly specified baseline kv cache block num %d",
                         kv_cache_config.test_block_num);
        block_num = static_cast<uint32_t>(kv_cache_config.test_block_num);
    } else {
        const auto block_budget       = blockBudgetForConfig(config);
        const bool explicit_kv_budget = kv_cache_config.kv_cache_mem_mb > 0;
        const auto default_crc_bytes =
            explicit_kv_budget && !crc_plan ? 0 : blockTreeTransferDeviceMemory(config, kv_cache_config);
        size_t kv_cache_mem_size;
        if (crc_plan && default_crc_bytes > 0) {
            const auto available_bytes = MemoryEvaluationHelper::availableCacheMemory(
                runtime_config, model_config, parallelism_config, warm_up_result, sp_config, &kv_cache_config);
            auto minimum_kv_bytes = block_budget.explicit_pool_reserve_bytes;
            addBudgetBytes(minimum_kv_bytes, block_budget.paged_block_bytes);
            addBudgetBytes(minimum_kv_bytes, block_budget.swa_block_bytes);
            size_t requested_kv_bytes = 0;
            if (explicit_kv_budget) {
                addBudgetBytes(requested_kv_bytes, 1024 * 1024, kv_cache_config.kv_cache_mem_mb);
            }
            const auto reserved_kv_bytes = std::max(minimum_kv_bytes, requested_kv_bytes);
            RTP_LLM_CHECK_WITH_INFO(
                available_bytes > reserved_kv_bytes,
                "available cache memory %zu bytes cannot fit KV cache (%zu bytes) and CRC workspaces",
                available_bytes,
                reserved_kv_bytes);
            const auto hard_limit = available_bytes - reserved_kv_bytes;
            // Ordinary sizing leaves most of the cache budget to KV pools.
            // An explicit pool budget takes priority over CRC concurrency.
            constexpr size_t kAutomaticCrcBudgetDivisor = 8;
            const auto       preferred_limit =
                explicit_kv_budget ? hard_limit : std::min(hard_limit, available_bytes / kAutomaticCrcBudgetDivisor);
            *crc_plan = planBlockTreeCrcWorkspaces(config, kv_cache_config, preferred_limit);
            RTP_LLM_CHECK_WITH_INFO(crc_plan->device_bytes <= hard_limit,
                                    "minimum CRC workspace needs %zu bytes, only %zu bytes remain after KV reservation",
                                    crc_plan->device_bytes,
                                    hard_limit);
            kv_cache_mem_size = explicit_kv_budget ? requested_kv_bytes : available_bytes - crc_plan->device_bytes;
            RTP_LLM_LOG_INFO("CRC transfer plan: batch=%zu slots_per_work_loop=%zu device_bytes=%zu kv_bytes=%zu",
                             crc_plan->batch_size,
                             crc_plan->slots_per_loop,
                             crc_plan->device_bytes,
                             kv_cache_mem_size);
        } else {
            kv_cache_mem_size = MemoryEvaluationHelper::getKVCacheMemorySize(runtime_config,
                                                                             kv_cache_config,
                                                                             model_config,
                                                                             parallelism_config,
                                                                             warm_up_result,
                                                                             sp_config,
                                                                             default_crc_bytes);
        }
        if (block_budget.explicit_pool_reserve_bytes > 0) {
            RTP_LLM_CHECK_WITH_INFO(kv_cache_mem_size >= block_budget.explicit_pool_reserve_bytes,
                                    "kv cache budget %zu MiB is smaller than explicitly-sized pool reservation %zu MiB "
                                    "(reduce explicitly sized pool blocks if needed)",
                                    kv_cache_mem_size / 1024 / 1024,
                                    block_budget.explicit_pool_reserve_bytes / 1024 / 1024);
            RTP_LLM_LOG_INFO("kv cache: total budget %zu MiB, explicitly-sized pool reserve %zu MiB",
                             kv_cache_mem_size / 1024 / 1024,
                             block_budget.explicit_pool_reserve_bytes / 1024 / 1024);
        }
        block_num = maxKVCacheBlockNumForBudget(kv_cache_mem_size, block_budget);
    }
    RTP_LLM_CHECK_WITH_INFO(block_num > 0, "kv cache needs at least one baseline block, got %u", block_num);
    RTP_LLM_CHECK_WITH_INFO(block_num <= config.maxBaselineBlockNum(),
                            "cache baseline=%u exceeds weighted pool int32 block ID bounds",
                            block_num);
    const auto kv_cache_seq_len = static_cast<uint64_t>(block_num) * config.seq_size_per_block;
    RTP_LLM_LOG_INFO("cache layout created: baseline_blocks=%u, baseline_token_span=%lu, draft_modules=%zu",
                     block_num,
                     kv_cache_seq_len,
                     config.moduleCount() - 1);
    if (kv_cache_seq_len < static_cast<uint64_t>(model_config.max_seq_len)) {
        RTP_LLM_LOG_WARNING("cache baseline token span %lu is below max_seq_len %ld (before per-pool block weights)",
                            kv_cache_seq_len,
                            model_config.max_seq_len);
    }
    // Only the baseline candidate is available here. Group capacities are
    // applied after runtime cross-rank agreement, before any pool allocation.
    return block_num;
}

uint32_t CacheConfigCreator::configureOffloadCapacity(CacheConfig&         config,
                                                      const KVCacheConfig& kv_cache_config,
                                                      size_t               gpu_bytes,
                                                      size_t               max_write_rows) {
    RTP_LLM_CHECK_WITH_INFO(kv_cache_config.enable_sparse_kv_offload, "tiered cache capacity requires sparse offload");
    if (const auto it = config.tier_pools.find(Tier::DEVICE); it != config.tier_pools.end()) {
        RTP_LLM_CHECK_WITH_INFO(
            std::all_of(it->second.begin(),
                        it->second.end(),
                        [](const auto& pool) { return pool.weight == 1 && pool.group_tags.size() <= 1; }),
            "sparse KV offload requires unit, unshared DEVICE KV cache pool block weights");
    }
    validateOffloadPolicy(kv_cache_config);
    RTP_LLM_CHECK_WITH_INFO(kv_cache_config.sparse_kv_offload_host_mb_per_rank >= 0,
                            "sparse_kv_offload_host_mb_per_rank must be non-negative");
    if (kv_cache_config.sparse_kv_offload_host_mb_per_rank == 0) {
        RTP_LLM_LOG_WARNING(
            "enable_sparse_kv_offload=true with sparse_kv_offload_host_mb_per_rank=0 allocates 0 pinned host blocks; "
            "set --sparse_kv_offload_host_mb_per_rank > 0 to offload KV to host memory");
    }
    TieredCacheBudget budget;
    budget.gpu_bytes = gpu_bytes;
    addBudgetBytes(budget.host_bytes, 1024 * 1024, kv_cache_config.sparse_kv_offload_host_mb_per_rank);
    if (kv_cache_config.test_block_num > 0) {
        budget.max_blocks = static_cast<uint32_t>(
            std::min<int64_t>(kv_cache_config.test_block_num, std::numeric_limits<int32_t>::max()));
    }
    std::map<std::string, TieredCacheConfig> tiered;
    for (const GroupBase& group : config.groups()) {
        const auto& policy      = group.policy;
        const auto  block_bytes = config.blockSizeBytesForGroup(group.tag);
        if (!policy.offload.enabled) {
            RTP_LLM_CHECK_WITH_INFO(policy.memory_placement == CacheMemoryPlacement::DEVICE,
                                    "sparse KV offload does not support non-DEVICE cache group tag=%s",
                                    group.tag.c_str());
            if (policy.explicit_block_num > 0) {
                addBudgetBytes(budget.fixed_gpu_bytes, block_bytes, policy.explicit_block_num);
            } else {
                addBudgetBytes(budget.common_gpu_block_bytes, block_bytes);
            }
            continue;
        }
        RTP_LLM_CHECK_WITH_INFO(policy.group_type == CacheGroupType::FULL && policy.explicit_block_num == 0
                                    && policy.memory_placement == CacheMemoryPlacement::DEVICE,
                                "offload tag=%s requires a paged FULL DEVICE group",
                                group.tag.c_str());
        RTP_LLM_CHECK_WITH_INFO(group.kvScaleStrideBytes() == 0,
                                "offload tag=%s does not support separate scale buffers",
                                group.tag.c_str());
        const auto pages  = group.kernelBlocksPerKvBlock();
        const auto layout = group.spec->entryLayout();
        layout.validate(group.kvBlockStrideBytes() / pages);
        const uint32_t page_rows = layout.rows_per_page;
        RTP_LLM_CHECK_WITH_INFO(pages <= UINT32_MAX / page_rows, "offload entry count overflow");
        const uint32_t rows     = page_rows * pages;
        const uint32_t selected = policy.offload.max_selected_rows;
        RTP_LLM_CHECK_WITH_INFO(policy.offload.max_requests > 0 && selected % policy.offload.max_requests == 0,
                                "offload selection capacity must contain a whole hot-cache quota per request");
        const TieredCacheConfig capacity{
            0, 0, selected, static_cast<uint32_t>(kv_cache_config.sparse_kv_offload_hbm_share_denominator)};
        const uint64_t resident = capacity.residentRows(page_rows);
        RTP_LLM_CHECK_WITH_INFO(
            selected > 0 && resident < static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
            "offload tag=%s needs a positive selection fitting int32 after page alignment, S=%u page=%u",
            group.tag.c_str(),
            selected,
            page_rows);
        budget.max_blocks =
            std::min<uint32_t>(budget.max_blocks, (std::numeric_limits<int32_t>::max() - resident) / rows);
        const size_t owners        = config.layerIdsForGroup(group.tag).size();
        if (owners == 0) {
            tiered.emplace(group.tag, capacity);
            continue;
        }
        const auto   runtime_count = config.offload_runtime_counts.find(group.tag);
        const size_t runtimes = runtime_count == config.offload_runtime_counts.end() ? owners : runtime_count->second;
        RTP_LLM_CHECK_WITH_INFO(runtimes > 0 && runtimes <= owners,
                                "offload tag=%s has invalid runtime count=%zu for %zu storages",
                                group.tag.c_str(),
                                runtimes,
                                owners);
        addBudgetBytes(budget.offload_block_bytes, block_bytes);
        RTP_LLM_CHECK_WITH_INFO(
            block_bytes % pages == 0, "offload tag=%s has a partial page stride", group.tag.c_str());
        addBudgetBytes(budget.fixed_gpu_bytes, block_bytes / pages, resident / page_rows);
        // Reserve worst-case per-layer 64 KiB GPUDirect RDMA stride padding.
        const size_t per_layer_page_bytes = group.kvBlockStrideBytes() / pages;
        const size_t layer_align_pad =
            kOffloadRdmaAlignmentBytes - std::gcd(per_layer_page_bytes, kOffloadRdmaAlignmentBytes);
        addBudgetBytes(budget.fixed_gpu_bytes, layer_align_pad, owners);
        // Per-runtime host mapping plus one shared owners scratch buffer per model/tag.
        // HBM backing rows never enter the hot cache and need no mapping/owners entries.
        const size_t owner_buffers = 1;
        addBudgetBytes(budget.host_gpu_metadata_bytes,
                       kOffloadHostMapBytesPerRow * static_cast<size_t>(rows),
                       runtimes + owner_buffers);
        addBudgetBytes(budget.common_gpu_block_bytes, kOffloadGenerationBytesPerBlock);  // generations shared by tag
        size_t runtime_fixed = 0;
        addBudgetBytes(runtime_fixed, kOffloadResidentMetaBytesPerRow, resident);
        addBudgetBytes(runtime_fixed, kOffloadSelectedScratchBytesPerRow, selected);
        // Request identity/generation, quota binding, per-request RR cursor and
        // pending counters. Admission reuses the existing write-index scratch.
        addBudgetBytes(runtime_fixed, kOffloadRequestMetaBytesPerRequest, policy.offload.max_requests);
        addBudgetBytes(runtime_fixed, kOffloadRuntimeScalarBytes);
        addBudgetBytes(budget.fixed_gpu_bytes, runtime_fixed, runtimes);
        size_t pack_indices = 0;
        addBudgetBytes(pack_indices, kOffloadWriteIndexBytesPerRow, max_write_rows);
        addBudgetBytes(budget.fixed_gpu_bytes, pack_indices, owners);
        addBudgetBytes(budget.fixed_gpu_bytes, block_bytes / pages, (max_write_rows + page_rows - 1) / page_rows);
        tiered.emplace(group.tag, capacity);
    }
    RTP_LLM_CHECK_WITH_INFO(!tiered.empty(), "model declares no sparse KV offload groups");
    const auto [hbm, host] = solveTieredCacheCapacity(budget);
    const uint32_t total   = hbm + host;
    for (auto& [tag, capacity] : tiered) {
        capacity.total_blocks    = total;
        capacity.hbm_blocks      = hbm;
        const auto&  group       = config.group(tag);
        const size_t block_bytes = config.blockSizeBytesForGroup(tag);
        const size_t page_rows   = group.spec->entryLayout().rows_per_page;
        const size_t resident    = capacity.residentRows(page_rows);
        const size_t hot_bytes   = (block_bytes / group.kernelBlocksPerKvBlock()) * (resident / page_rows);
        RTP_LLM_LOG_INFO("sparse KV offload tag=%s H=%u P=%u N=%u R=%u S=%u host_bytes=%zu resident_bytes=%zu",
                         tag.c_str(),
                         hbm,
                         host,
                         total,
                         static_cast<uint32_t>(resident),
                         capacity.max_selected_rows,
                         static_cast<size_t>(host) * block_bytes,
                         static_cast<size_t>(hbm) * block_bytes + hot_bytes);
    }
    config.tiered_cache_configs = std::move(tiered);
    const size_t hbm_bytes      = static_cast<size_t>(hbm) * budget.offload_block_bytes;
    const size_t common_bytes   = static_cast<size_t>(total) * budget.common_gpu_block_bytes;
    const size_t host_meta      = static_cast<size_t>(host) * budget.host_gpu_metadata_bytes;
    RTP_LLM_LOG_INFO(
        "sparse KV offload bytes: GPU=%zu host=%zu HBM_backing=%zu common_gpu=%zu host_metadata=%zu fixed_gpu=%zu",
        budget.fixed_gpu_bytes + hbm_bytes + common_bytes + host_meta,
        static_cast<size_t>(host) * budget.offload_block_bytes,
        hbm_bytes,
        common_bytes,
        host_meta,
        budget.fixed_gpu_bytes);
    return total;
}

uint32_t CacheConfigCreator::computeLocalOffloadConfig(CacheConfig&                       config,
                                                       const ModelConfig&                 model_config,
                                                       const RuntimeConfig&               runtime_config,
                                                       const KVCacheConfig&               kv_cache_config,
                                                       const ParallelismConfig&           parallelism_config,
                                                       const std::optional<WarmUpResult>& warm_up_result) {
    const auto bytes = MemoryEvaluationHelper::getKVCacheMemorySize(
        runtime_config, kv_cache_config, model_config, parallelism_config, warm_up_result, std::nullopt);
    RTP_LLM_CHECK_WITH_INFO(runtime_config.max_generate_batch_size > 0,
                            "offload requires a positive decode batch size");
    const size_t query_tokens = std::max<int64_t>(1, model_config.gen_num_per_cycle + 1);
    RTP_LLM_CHECK_WITH_INFO(query_tokens <= std::numeric_limits<size_t>::max()
                                                / static_cast<size_t>(runtime_config.max_generate_batch_size),
                            "sparse KV offload write capacity overflow");
    return configureOffloadCapacity(
        config, kv_cache_config, bytes, runtime_config.max_generate_batch_size * query_tokens);
}

uint32_t CacheConfigCreator::synchronizeOffloadConfig(CacheConfig&             config,
                                                      const ParallelismConfig& parallelism_config) {
    RTP_LLM_CHECK_WITH_INFO(!config.tiered_cache_configs.empty(), "missing sparse KV offload capacity");
    const auto&    local = config.tiered_cache_configs.begin()->second;
    const uint32_t hbm   = synchronizeBlockNum(local.hbm_blocks, parallelism_config, config);
    // Encode P + 1 because the existing capacity agreement requires positive counts.
    const uint32_t host = synchronizeBlockNum(local.total_blocks - local.hbm_blocks + 1, parallelism_config) - 1;
    RTP_LLM_CHECK_WITH_INFO(hbm >= 2, "sparse KV offload requires two HBM blocks on every rank");
    for (auto& [tag, capacity] : config.tiered_cache_configs) {
        capacity.hbm_blocks   = hbm;
        capacity.total_blocks = hbm + host;
    }
    return hbm + host;
}

uint32_t CacheConfigCreator::synchronizeBlockNum(uint32_t                 candidate_block_num,
                                                 const ParallelismConfig& parallelism_config) {
    const auto layout     = RankLayout::fromParallelismConfig(parallelism_config);
    const auto group_size = static_cast<size_t>(layout.laneStride());
    if (group_size > 1) {
        RTP_LLM_CHECK_WITH_INFO(candidate_block_num <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max()),
                                "candidate cache block count exceeds collective int32 range");
        const auto local_rank     = static_cast<size_t>(layout.stageRank());
        auto       block_num_t    = torch::empty({static_cast<int64_t>(group_size)}, torch::kInt32).pin_memory();
        auto       block_num_ptr  = block_num_t.data_ptr<int>();
        block_num_ptr[local_rank] = static_cast<int>(candidate_block_num);
        execAllGather({{block_num_t}, ParallelMode::STAGE});
        execSyncCommunication(false);
        cudaSyncAndCheck();

        // Main retired the FFN-disaggregation role; the FFN sizing cohort is
        // gone, so the confirmation always runs in the attention role.
        return selectConfirmedBlockNum(block_num_ptr, group_size, /*is_ffn_service=*/false);
    }
    return candidate_block_num;
}

CacheConfigCreator::SizingSignature
CacheConfigCreator::sizingSignature(const CacheConfig& config, uint32_t baseline, bool is_ffn_service) {
    // Stable byte encoding and two independently seeded 64-bit FNV streams.
    // Do not use std::hash or raw structs (padding and enum sizes are not a
    // portable collective contract). This is an agreement checksum, not an ID
    // used for prefix reuse or PD cache-store interoperability.
    uint64_t   first  = 14695981039346656037ull;
    uint64_t   second = 7809847782465536322ull;
    const auto byte   = [&](uint8_t value) {
        first  = (first ^ value) * 1099511628211ull;
        second = (second ^ value) * 1099511628211ull;
    };
    const auto number = [&](uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            byte(static_cast<uint8_t>(value & 0xff));
            value >>= 8;
        }
    };
    number(1);  // Signature format version.
    // Main #1574's tail-retention knob replaces the old linear_step sizing
    // input in the cross-rank sizing signature.
    number(static_cast<uint64_t>(config.reuse_cache_tail_blocks));
    number(config.groups().size());
    for (const GroupBase& group : config.groups()) {
        number(group.tag.size());
        for (unsigned char character : group.tag) {
            byte(character);
        }
        const auto& policy = group.policy;
        number(static_cast<uint64_t>(policy.group_type));
        number(policy.explicit_block_num);
        number(policy.charge_to_paged_budget);
        number(static_cast<uint64_t>(policy.memory_placement));
        number(policy.enable_prefix_reuse);
        number(policy.reservable);
        number(policy.active_tail_blocks);
        number(policy.validate_tail_blocks);
        number(static_cast<uint64_t>(policy.cp_mapping));
        number(static_cast<uint64_t>(policy.cp_slice));
        number(policy.sliding_window_size);
        for (const auto tier : {Tier::DEVICE, Tier::HOST, Tier::DISK}) {
            const auto* pool_config = CacheConfig::findPoolConfig(config.tier_pools, tier, group.tag);
            const auto& pool_name   = pool_config ? pool_config->pool_name : group.tag;
            if (pool_config) {
                number(pool_config->weight);
            }
            number(pool_name.size());
            for (unsigned char character : pool_name) {
                byte(character);
            }
        }
        number(config.blockWeight(group.tag));
        if (baseline > 0) {
            number(config.layerIdsForGroup(group.tag).empty() ? 0 : config.blockNumForGroup(group, baseline));
        }
    }
    SizingSignature result{};
    // Legacy FFN disaggregation once shared the collective scope with attention
    // ranks while holding a baseline of one, so the signature still encodes the
    // role slot; attention ranks always fill 0. Keep the slot for signature
    // stability across versions.
    result[0] = is_ffn_service ? 1 : 0;
    // Encode into fixed-width int32 tensor words without signed narrowing.
    const std::array<uint32_t, 4> words{static_cast<uint32_t>(first),
                                        static_cast<uint32_t>(first >> 32),
                                        static_cast<uint32_t>(second),
                                        static_cast<uint32_t>(second >> 32)};
    std::memcpy(result.data() + 1, words.data(), sizeof(words));
    return result;
}

void CacheConfigCreator::validateSizingSignatures(const int32_t* signatures, size_t rank_count) {
    RTP_LLM_CHECK_WITH_INFO(signatures != nullptr && rank_count > 0,
                            "cross-rank cache sizing signatures must not be empty");
    constexpr size_t              width = std::tuple_size<SizingSignature>::value;
    std::array<const int32_t*, 2> first_by_role{};
    for (size_t rank = 0; rank < rank_count; ++rank) {
        const auto*   signature = signatures + rank * width;
        const int32_t role      = signature[0];
        RTP_LLM_CHECK_WITH_INFO(
            role == 0 || role == 1, "invalid cache sizing cohort=%d from TP/DP rank %zu", role, rank);
        const auto* first = first_by_role[role];
        if (first == nullptr) {
            first_by_role[role] = signature;
            continue;
        }
        RTP_LLM_CHECK_WITH_INFO(std::equal(first + 1, first + width, signature + 1),
                                "cache pool sizing mismatch within %s cohort at TP/DP rank %zu; "
                                "pool topology, policies, weights and final capacities must agree",
                                role == 1 ? "FFN" : "attention",
                                rank);
    }
}

uint32_t CacheConfigCreator::synchronizeBlockNum(uint32_t                 candidate_block_num,
                                                 const ParallelismConfig& parallelism_config,
                                                 const CacheConfig&       config) {
    // Main retired the DP_AND_TP collective scope: the sizing agreement runs
    // over the same stage-scoped lane as the block-num confirmation below
    // (all TP/DP ranks of the current PP stage).
    const auto layout     = RankLayout::fromParallelismConfig(parallelism_config);
    const auto group_size = static_cast<size_t>(layout.laneStride());
    if (group_size <= 1) {
        return candidate_block_num;
    }
    const size_t     local_rank = static_cast<size_t>(layout.stageRank());
    constexpr size_t width      = std::tuple_size<SizingSignature>::value;
    const auto       agree      = [&](uint32_t baseline) {
        // Main retired the FFN-disaggregation role; the sizing agreement
        // always runs in the attention cohort.
        const auto signature = sizingSignature(config, baseline, /*is_ffn_service=*/false);
        // Shape never depends on local pool count or the JSON configuration.
        // Even inconsistent topologies therefore reach the same collective.
        auto  tensor = torch::empty({static_cast<int64_t>(group_size * width)}, torch::kInt32).pin_memory();
        auto* data   = tensor.data_ptr<int32_t>();
        std::copy(signature.begin(), signature.end(), data + local_rank * width);
        execAllGather({{tensor}, ParallelMode::STAGE});
        execSyncCommunication(false);
        cudaSyncAndCheck();
        validateSizingSignatures(data, group_size);
    };
    agree(0);
    const auto confirmed = synchronizeBlockNum(candidate_block_num, parallelism_config);
    agree(confirmed);
    return confirmed;
}

uint32_t CacheConfigCreator::selectConfirmedBlockNum(const int* candidates, size_t count, bool is_ffn_service) {
    RTP_LLM_CHECK_WITH_INFO(candidates != nullptr && count > 0, "cross-rank cache candidates must not be empty");
    if (is_ffn_service) {
        return 1;
    }
    const auto confirmed = *std::min_element(candidates, candidates + count);
    RTP_LLM_CHECK_WITH_INFO(confirmed > 0, "cross-rank cache block count must be positive");
    return static_cast<uint32_t>(confirmed);
}

}  // namespace rtp_llm

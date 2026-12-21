#pragma once

#if defined(USE_PPU) && USE_PPU
#include <algorithm>
#include <climits>
#include <cstdint>
#include <utility>
#include "rtp_llm/cpp/normal_engine/BatchPrefixGraphValidation.h"
#include "rtp_llm/cpp/normal_engine/NormalModelInputGatherer.h"

namespace rtp_llm {
// Validate after final grouping, while both lengths and physical pages are host-resident.
// An absent snapshot keeps the original eager fallback. A broken shared-page dependency
// must not be issued to eager attention either.
inline absl::Status collectPpuFa3PrefixSnapshot(GptModelInputs&                       input,
                                                const StreamGroups&                   streams,
                                                const NormalModelInputGathererConfig& config) {
    const auto page_size = config.kernel_seq_size_per_block;
    if (input.is_fake_stream || streams.totalDecodeBatchSize() != 0 || page_size == 0 || page_size > INT_MAX
        || config.kv_cache_group_types.size() != 1 || config.kv_cache_group_types[0] != CacheGroupType::FULL)
        return absl::OkStatus();
    const auto& prefix = input.prefix_lengths;
    if (!prefix.defined() || !prefix.is_cpu() || !prefix.is_contiguous() || prefix.scalar_type() != torch::kInt32
        || prefix.numel() == 0)
        return absl::OkStatus();
    const auto* lengths = prefix.data_ptr<int32_t>();
    if (std::none_of(lengths, lengths + prefix.numel(), [](int32_t n) { return n > 0; }))
        return absl::OkStatus();

    const auto&   table = input.kv_cache_kernel_block_id;
    const int64_t batch = prefix.numel();
    if (!table.defined() || !table.is_cpu() || !table.is_contiguous() || table.dim() != 3 || table.size(0) != 1
        || table.size(1) != batch || table.size(2) <= 0 || table.size(2) > INT32_MAX - 3
        || !input.input_lengths.is_cpu() || !input.input_lengths.is_contiguous()
        || input.input_lengths.numel() != batch) {
        return absl::OkStatus();
    }
    const int width = static_cast<int>(table.size(2));
    auto      snapshot =
        torch::empty({batch, table.size(2) + 3}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
    BatchPrefixGraphValidation validation(static_cast<int>(page_size));
    int                        row = 0;
    for (const auto& stream : streams.contextStreams()) {
        const auto& resource = stream->streamCacheResource();
        const int   block    = stream->seqSizePerBlock();
        if (block <= 0 || block % page_size || !resource.prefixGraphResourceReady() || stream->queryPdSep()
            || stream->isMiddleChunk() || stream->currentBatchSize() != 1 || row >= batch)
            return absl::OkStatus();
        int32_t*      out    = snapshot.data_ptr<int32_t>() + row * (width + 3);
        const int     q      = input.input_lengths.data_ptr<int32_t>()[row];
        const int     p      = lengths[row];
        const int64_t shared = static_cast<int64_t>(resource.batchPrivateMatchCount()) * block;
        if (p < 0 || p % block || p != stream->initialReuseLength() || p != stream->deviceReuseLength() || q <= 0
            || !stream->hasCacheKeys())
            return absl::OkStatus();
        if (shared < 0 || shared > p)
            return absl::FailedPreconditionError("Invalid private prefix length");
        out[0] = q;
        out[1] = p;
        out[2] = static_cast<int32_t>(shared);
        std::copy_n(table.data_ptr<int32_t>() + row * width, width, out + 3);
        const auto& keys = stream->cacheKeys(0);
        if (!validation.add(out + 3,
                            width,
                            keys.data(),
                            static_cast<int>(keys.size()),
                            block,
                            q,
                            p,
                            out[2],
                            stream->batchEpoch())) {
            return absl::FailedPreconditionError("Inconsistent prefix page mapping");
        }
        ++row;
    }
    if (row != batch)
        return absl::OkStatus();
    if (!validation.valid())
        return absl::FailedPreconditionError("Prefix page writer missing or inconsistent");
    input.prefill_prefix_snapshot = std::move(snapshot);
    return absl::OkStatus();
}
}  // namespace rtp_llm
#endif

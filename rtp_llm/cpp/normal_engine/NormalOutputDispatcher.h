#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>

#include <torch/all.h>
#include <utility>
#include <vector>
#include "absl/status/status.h"
#include "autil/LockFreeThreadPool.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"
#include "rtp_llm/cpp/models/SampleInfos.h"

namespace rtp_llm {

/** Set blocking=false to defer the D2H wait; the caller must complete the copies before reading CPU outputs. */
std::optional<PromptLogitsOutput> makePromptLogitsOutput(const torch::Tensor& request_logits,
                                                         const torch::Tensor& request_tokens,
                                                         int                  top_k,
                                                         int                  start,
                                                         int                  end,
                                                         bool                 return_target_logprob,
                                                         bool                 blocking = true);

std::optional<ErrorInfo> collectStreamSamplerError(const std::vector<std::optional<ErrorInfo>>& processor_errors,
                                                   const torch::Tensor&                         success_cpu,
                                                   int                                          batch_idx_in,
                                                   int                                          cur_batch_size);

struct DispatchTiming {
    int64_t token_prep_us          = 0;
    int64_t d2h_launch_us          = 0;
    int64_t d2h_sync_us            = 0;
    int64_t d2h_sync2_us           = 0;
    int64_t stream_loop_us         = 0;
    int64_t stream_task_us         = 0;
    int64_t stream_update_us       = 0;
    int64_t stream_count           = 0;
    int64_t h2_model_done_pending  = 0;
    int64_t h2_sampler_done_pending = 0;
    int64_t h2_copy_done_pending   = 0;
    // Control probes: after the stream synchronize these must read complete
    // (0) if event query works on this device, otherwise query() is unusable.
    int64_t h2_model_done_after_sync   = 0;
    int64_t h2_sampler_done_after_sync = 0;
    // v4 split probe: time spent waiting for sampler GPU work after its event,
    // and the residual copy wait measured by the stream synchronize.
    int64_t h2_sampler_tail_us         = 0;
    int64_t h2_copy_tail_us            = 0;
};

struct DispatchEvents {
    std::shared_ptr<torch::Event> model_done;
    std::shared_ptr<torch::Event> sampler_done;
};

class NormalOutputDispatcher {
public:
    explicit NormalOutputDispatcher(std::vector<int64_t> output_vocab_ids = {}, int async_worker_count = 0);
    ~NormalOutputDispatcher();

    absl::Status dispatch(const StreamGroups& stream_groups, const MergedOutput& merge_outputs, bool measure_sync2 = false, const DispatchEvents* events = nullptr) const;
    DispatchTiming lastDispatchTiming() const {
        return last_dispatch_timing_;
    }

private:
    bool restoreCurrentTokenIds(const GenerateStreamPtr& stream,
                                torch::Tensor&           batch_token_ids,
                                torch::Tensor&           current_token_ids,
                                size_t                   token_position) const;

    void dispatchSingleStream(GenerateStreamPtr    stream,
                              const MergedOutput&  merge_outputs,
                              int                  batch_idx_in,
                              int                  batch_idx_out,
                              int                  token_offset,
                              bool                 return_all_probs,
                              const torch::Tensor& new_tokens_all,
                              const torch::Tensor& token_ids_cpu,
                              const torch::Tensor& success_cpu,
                              const torch::Tensor& custom_output_cpu,
                              int                  custom_output_batch_idx,
                              bool                 return_content_logprobs,
                              int                  logprobs_batch_idx,
                              const torch::Tensor& token_logprobs_cpu,
                              const torch::Tensor& top_logprob_token_ids_cpu,
                              const torch::Tensor& top_logprobs_cpu,
                              std::atomic<int64_t>* stream_update_us = nullptr) const;

private:
    std::vector<int64_t>                       output_vocab_ids_;
    std::unique_ptr<autil::LockFreeThreadPool> thread_pool_;
    mutable DispatchTiming                     last_dispatch_timing_;
};

}  // namespace rtp_llm

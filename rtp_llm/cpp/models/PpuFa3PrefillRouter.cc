#include "rtp_llm/cpp/models/PpuFa3PrefillRouter.h"

#if USING_CUDA && defined(USE_PPU) && USE_PPU
#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"
#include "rtp_llm/cpp/cuda_graph/generation_prefill_cuda_graph_replay_metadata.h"
#include "rtp_llm/cpp/models/PpuFa3Profiles.h"
#include <atomic>
#include <cstdlib>
#include <string>
#include <string_view>

namespace rtp_llm {
namespace {

// The native runner retains its Python model at teardown. The capture adapter
// is local to this runner and must not keep an extra reference to the model.
class PpuFa3CaptureRunner final: public CudaGraphRunner {
public:
    PpuFa3CaptureRunner(const GraphParams& params, const py::object& model, bool prefix):
        CudaGraphRunner(params, model) {
        if (prefix) {
            auto kv            = torch::empty({static_cast<int64_t>(params.max_context_batch_size) + 1},
                                              torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
            ppu_prefix_replay_ = [kv](const PyAttentionInputs& src,
                                      PyAttentionInputs&       dst,
                                      const CudaGraphState&    state,
                                      const torch::Tensor&     padding,
                                      CopyAsync copy) { preparePrefixReplay(src, dst, state, padding, kv, copy); };
        }
    }

    ~PpuFa3CaptureRunner() override {
        py::gil_scoped_acquire gil;
        py_instance_ = py::object();
    }

private:
    static void preparePrefixReplay(const PyAttentionInputs& src,
                                    PyAttentionInputs&       dst,
                                    const CudaGraphState&    state,
                                    const torch::Tensor&     padding,
                                    const torch::Tensor&     kv,
                                    CopyAsync                copy) {
        const int batch = state.current_batch_size;
        const int slots = static_cast<int>(dst.prefix_lengths.numel());
        RTP_LLM_CHECK_WITH_INFO(batch > 0 && batch < slots && slots + 1 == kv.numel()
                                    && src.prefix_lengths.numel() == batch,
                                "PPU prefix graph slot count changed");
        if (!src.prefill_prefix_snapshot.defined()) {
            const auto* prefix = src.prefix_lengths.data_ptr<int32_t>();
            RTP_LLM_CHECK_WITH_INFO(std::all_of(prefix, prefix + batch, [](int p) { return p == 0; }),
                                    "Missing nonzero prefix snapshot at replay");
        }
        auto* p = dst.prefix_lengths.data_ptr<int32_t>();
        auto* q = dst.cu_seqlens.data_ptr<int32_t>();
        // Use the engine's existing Q/padding planner. The last slot owns only padding.
        RTP_LLM_CHECK_WITH_INFO(prepareGenerationPrefillCudaGraphReplayMetadata(dst.input_lengths.data_ptr<int32_t>(),
                                                                                dst.input_lengths.numel(),
                                                                                q,
                                                                                dst.cu_seqlens.numel(),
                                                                                padding.data_ptr<int32_t>(),
                                                                                padding.numel(),
                                                                                batch,
                                                                                slots - 1,
                                                                                state.real_token_count,
                                                                                state.graph_token_capacity),
                                "PPU prefix graph replay metadata is inconsistent");
        RTP_LLM_CHECK_WITH_INFO(preparePpuFa3PrefixSlots(
                                    src.prefix_lengths.data_ptr<int32_t>(), batch, q, slots, p, kv.data_ptr<int32_t>()),
                                "PPU prefix graph KV boundary overflow");

        const size_t lengths_bytes = slots * sizeof(int32_t);
        const size_t offsets_bytes = (slots + 1) * sizeof(int32_t);
        copy(dst.input_lengths, dst.input_lengths_device, lengths_bytes);
        copy(dst.prefix_lengths, dst.prefix_lengths_device, lengths_bytes);
        copy(dst.cu_seqlens, dst.cu_seqlens_device, offsets_bytes);
        copy(kv, dst.cu_kv_seqlens_device, offsets_bytes);
        copy(padding, dst.padding_offset, state.graph_token_capacity * sizeof(int32_t));
        dst.context_total_kv_length = kv.data_ptr<int32_t>()[slots];
    }
};

std::unique_ptr<GraphBase> capture(const GraphParams& params, const py::object& adapter, bool prefix = false) {
    return std::unique_ptr<GraphBase>(
        CudaGraphRunner::initializeCapture(std::make_unique<PpuFa3CaptureRunner>(params, adapter, prefix)));
}

// Each profile owns a native runner with exactly one token bucket. Consequently
// buffers, events and graph keys are private to the selected request capacity.
class PpuFa3PrefillRouter final: public GraphBase {
public:
    PpuFa3PrefillRouter(const GraphParams& params, const py::object& model, std::vector<PpuFa3Profile> profiles,
                        std::unique_ptr<GraphBase> original):
        GraphBase(model), params_(params), profiles_(std::move(profiles)), original_(std::move(original)) {}

    void setUnifiedProfiles(std::vector<PpuFa3Profile> profiles, bool flashinfer) {
        flashinfer_      = flashinfer;
        prefix_profiles_ = std::move(profiles);
    }

    bool hasPrefixGraphs() const {
        return !prefix_profiles_.empty();
    }

    void initCapture() override {
        runners_.reserve(profiles_.size() + prefix_profiles_.size());
        // Unified mode deliberately does not capture the original zero-prefix
        // runner. A miss must go eager instead of silently changing graph family.
        py::object adapter;
        if (hasPrefixGraphs()) {
            adapter = py::module_::import("rtp_llm.models_py.modules.factory.attention.ppu_impl.full_prefill_metadata")
                          .attr("PpuPagedCaptureModel");
        } else {
            adapter = py::type::of(original_->py_instance_);
        }
        for (const auto& p : profiles_) {
            GraphParams params = params_;
            params.prefill_capture_seq_lens                   = {p.tokens};
            params.max_context_batch_size                     = static_cast<size_t>(p.requests) + 1;
            params.generation_prefill_cuda_graph_max_requests = p.requests;
            runners_.push_back(capture(params, adapter(py_instance_, p.query_limit)));
            RTP_LLM_LOG_INFO("PPU FA3 graph profile key=%d T=%d R=%d L=%d", p.key, p.tokens, p.requests, p.query_limit);
        }
        // One runner per geometry. Unified mode uses this same catalog for
        // zero-prefix writers, ordinary hits and batch-private shared pages.
        for (const auto& p : prefix_profiles_) {
            GraphParams params                                = params_;
            params.prefill_capture_seq_lens                   = {p.tokens};
            params.max_context_batch_size                     = static_cast<size_t>(p.requests) + 1;
            params.generation_prefill_cuda_graph_max_requests = p.requests;
            auto model = adapter(py_instance_, flashinfer_ ? "flashinfer" : "fa3", params.request_max_seq_len);
            runners_.push_back(capture(params, model, true));
            const int page_size = model.attr("kernel_page_size").cast<int>();
            RTP_LLM_CHECK_WITH_INFO(page_size > 0 && (!kernel_page_size_ || kernel_page_size_ == page_size),
                                    "PPU prefix graph buckets must use the same kernel page size");
            kernel_page_size_ = page_size;
            RTP_LLM_LOG_INFO("PPU %s prefix graph T=%d R=%d L=%d C=%d",
                             flashinfer_ ? "FlashInfer" : "FA3",
                             p.tokens,
                             p.requests,
                             p.query_limit,
                             params.request_max_seq_len);
        }
    }

    bool canRun(const PyModelInputs& inputs, CudaGraphState& state, CudaGraphCheckMode mode) override {
        const auto index = select(inputs);
        if (hasPrefixGraphs() && index == profiles_.size()) {
            const auto& lengths = inputs.attention_inputs.input_lengths;
            state.generation_prefill_status =
                lengths.defined() && lengths.numel() > params_.generation_prefill_cuda_graph_max_requests ?
                    GenerationPrefillCudaGraphStatus::REQUEST_COUNT_EXCEED_CAPTURE_LIMIT :
                    GenerationPrefillCudaGraphStatus::REQUEST_NOT_SUPPORTED;
            return false;
        }
        // Bind the final page table only at forward. No early staging can
        // survive a late remap or a failed admission.
        if (isPrefix(index) && mode == CudaGraphCheckMode::PREPARE)
            return false;
        return runner(index).canRun(inputs, state, mode);
    }

    void prepareAttentionInputs(const PyModelInputs& inputs, CudaGraphState& state, bool skip_sync) override {
        runner(select(inputs)).prepareAttentionInputs(inputs, state, skip_sync);
    }

    void updateKVCacheKernelBlockId(const PyModelInputs& inputs, CudaGraphState& state) override {
        runner(select(inputs)).updateKVCacheKernelBlockId(inputs, state);
    }

    PyModelOutputs forward(const PyModelInputs& inputs, CudaGraphState& state) override {
        const size_t index = select(inputs);
        auto outputs = runner(index).forward(inputs, state);
        const uint64_t count = replay_count_.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((count & (count - 1)) == 0) {
            RTP_LLM_LOG_INFO("PPU %s prefill replay_count=%llu bucket=%d profile_key=%d request_capacity=%d",
                             flashinfer_ ? "FlashInfer" : "FA3",
                             static_cast<unsigned long long>(count),
                             state.graph_token_capacity,
                             isPrefix(index) ? prefix_profiles_[index - profiles_.size() - 1].key :
                                               (index == profiles_.size() ? 0 : profiles_[index].key),
                             state.graph_request_capacity);
        }
        if (isPrefix(index) && inputs.attention_inputs.prefill_prefix_snapshot.defined()
            && (count <= 64 || (count & (count - 1)) == 0)) {
            const auto& s       = inputs.attention_inputs.prefill_prefix_snapshot;
            int64_t     history = 0, shared = 0;
            for (int i = 0; i < s.size(0); ++i) {
                const auto* row = s.data_ptr<int32_t>() + i * s.size(1);
                history += row[1] - row[2];
                shared += row[2];
            }
            RTP_LLM_LOG_INFO("PPU %s prefix replay bucket=%d batch=%d tokens=%d history=%lld private=%lld",
                             flashinfer_ ? "FlashInfer" : "FA3",
                             state.graph_token_capacity,
                             state.real_request_count,
                             state.real_token_count,
                             static_cast<long long>(history),
                             static_cast<long long>(shared));
        }
        return outputs;
    }

    void setPositionEncoding(torch::Tensor value) override {
        if (original_)
            original_->setPositionEncoding(value);
        for (auto& r : runners_) {
            r->setPositionEncoding(value);
        }
    }

    void setTokenTypeEmbedding(torch::Tensor value) override {
        if (original_)
            original_->setTokenTypeEmbedding(value);
        for (auto& r : runners_) {
            r->setTokenTypeEmbedding(value);
        }
    }

    void setInputEmbeddingScalar(float value) override {
        if (original_)
            original_->setInputEmbeddingScalar(value);
        for (auto& r : runners_) {
            r->setInputEmbeddingScalar(value);
        }
    }

    bool captureSessionMayBeDirty() const override {
        return (original_ && original_->captureSessionMayBeDirty())
               || std::any_of(
                   runners_.begin(), runners_.end(), [](const auto& r) { return r->captureSessionMayBeDirty(); });
    }

private:
    // Preparation and replay can interleave across threads. Route from the
    // immutable host lengths each time, never from a shared "last profile".
    size_t select(const PyModelInputs& inputs) const {
        const auto& attn    = inputs.attention_inputs;
        const auto& lengths = attn.input_lengths;
        if (!lengths.defined() || !lengths.is_cpu() || lengths.scalar_type() != torch::kInt32
            || lengths.dim() != 1 || !lengths.is_contiguous()
            || lengths.numel() > params_.generation_prefill_cuda_graph_max_requests) {
            return profiles_.size();
        }
        if (hasPrefixGraphs()) {
            return selectPrefix(attn);
        }
        return selectPpuFa3Profile(profiles_, params_.prefill_capture_seq_lens, lengths.data_ptr<int32_t>(),
                                   static_cast<int>(lengths.numel()));
    }

    // Without reuse the sentinel selects the original runner. With reuse it signals a miss.
    bool isPrefix(size_t index) const {
        return index > profiles_.size();
    }

    size_t selectPrefix(const PyAttentionInputs& a) const {
        const size_t miss  = profiles_.size();
        const auto&  p     = a.prefix_lengths;
        const auto&  q     = a.input_lengths;
        const auto&  s     = a.prefill_prefix_snapshot;
        const auto&  table = a.kv_cache_kernel_block_id;
        const int    batch = static_cast<int>(q.numel());
        if (!p.defined() || !p.is_cpu() || !p.is_contiguous() || p.scalar_type() != torch::kInt32 || p.dim() != 1
            || p.numel() != batch || !table.defined() || !table.is_cpu() || !table.is_contiguous()
            || table.scalar_type() != torch::kInt32 || table.dim() != 2 || table.size(0) != batch)
            return miss;
        const bool snapshot = s.defined();
        if (snapshot
            && (!s.is_cpu() || !s.is_contiguous() || s.dim() != 2 || s.size(0) != batch
                || s.size(1) != table.size(1) + 3 || s.scalar_type() != torch::kInt32))
            return miss;
        const auto* prefix  = p.data_ptr<int32_t>();
        const auto* lengths = q.data_ptr<int32_t>();
        const auto  index   = selectPpuUnifiedProfile(
            prefix_profiles_, lengths, prefix, batch, params_.request_max_seq_len, snapshot, kernel_page_size_);
        if (index == prefix_profiles_.size())
            return miss;
        if (!snapshot)
            return miss + 1 + index;
        bool changed = false, hasPrivate = false;
        for (int i = 0; i < batch; ++i) {
            const auto* row = s.data_ptr<int32_t>() + i * s.size(1);
            if (row[0] != lengths[i] || row[1] != prefix[i])
                return miss;
            hasPrivate          = hasPrivate || row[2] > 0;
            const auto* current = table.data_ptr<int32_t>() + i * table.size(1);
            changed             = changed || !std::equal(row + 3, row + s.size(1), current);
        }
        RTP_LLM_CHECK_WITH_INFO(!changed || !hasPrivate, "A batch-private prefix page changed after validation");
        return changed ? miss : miss + 1 + index;
    }

    GraphBase& runner(size_t index) {
        if (index == profiles_.size()) {
            RTP_LLM_CHECK_WITH_INFO(original_ != nullptr, "Unified PPU forward without a selected graph");
            return *original_;
        }
        return *runners_[isPrefix(index) ? index - 1 : index];
    }

    bool                       flashinfer_ = false;
    std::vector<PpuFa3Profile> prefix_profiles_;

    // Use the public GraphBase interface: the concrete runner keeps its
    // embedding setter overrides private. Virtual dispatch is unchanged.
    GraphParams                            params_;
    std::vector<PpuFa3Profile>              profiles_;
    int                                     kernel_page_size_ = 0;
    std::unique_ptr<GraphBase>              original_;
    std::vector<std::unique_ptr<GraphBase>> runners_;
    std::atomic<uint64_t>                   replay_count_{0};
};

}  // namespace

bool hasPpuFa3PrefixGraphs(const GraphBase* runner) {
    const auto* router = dynamic_cast<const PpuFa3PrefillRouter*>(runner);
    return router && router->hasPrefixGraphs();
}

std::unique_ptr<GraphBase>
tryCreatePpuFa3PrefillRouter(const GraphParams& params, const py::object& model, bool reuse_enabled) {
    const auto env = [](const char* key) -> std::string_view {
        const char* value = std::getenv(key);
        return value ? value : "";
    };
    const std::string spec(env("PPU_FA3_FULL_PREFILL_GRAPH_PROFILES"));
    if (params.role != CudaGraphRole::GENERATION_PREFILL || params.sequence_parallel_size != 1)
        return nullptr;
    const bool flashinfer = reuse_enabled && env("PPU_USE_FLASHINFER_FULL_PREFILL_GRAPH") == "1";
    if (!flashinfer
        && !ppuFa3ProfilesEnabled(spec,
                                  env("PPU_USE_FA3_FULL_PREFILL_GRAPH"),
                                  env("PPU_USE_FA3_PREFILL"),
                                  params.sequence_parallel_size,
                                  reuse_enabled)) {
        return nullptr;
    }
    py::gil_scoped_acquire gil;
    std::unique_ptr<GraphBase> original;
    if (!reuse_enabled) {
        auto adapter = py::module_::import("rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_full_prefill")
                           .attr("PpuFa3CaptureModel")(model);
        original     = capture(params, adapter);
        if (adapter.attr("supported").ptr() != Py_True)
            return original;
    }
    GraphParams sorted = params;
    auto& buckets = sorted.prefill_capture_seq_lens;
    std::sort(buckets.begin(), buckets.end());
    buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
    const int                  max_requests = params.generation_prefill_cuda_graph_max_requests;
    std::vector<PpuFa3Profile> profiles;
    std::vector<PpuFa3Profile> shared;
    if (reuse_enabled) {
        shared = ppuUnifiedProfiles(buckets, max_requests, flashinfer);
        if (shared.empty())
            return original;
        RTP_LLM_LOG_INFO(
            "PPU unified paged graphs backend=%s count=%zu", flashinfer ? "flashinfer" : "fa3", shared.size());
    } else {
        profiles = parsePpuFa3Profiles(spec, buckets, max_requests);
        if (profiles.empty())
            return original;
        RTP_LLM_LOG_INFO("PPU FA3 prefill profiles mode=%s count=%zu",
                         spec.empty() || spec == "auto" ? "auto" : "manual",
                         profiles.size());
    }
    auto router = std::make_unique<PpuFa3PrefillRouter>(sorted, model, std::move(profiles), std::move(original));
    if (reuse_enabled)
        router->setUnifiedProfiles(std::move(shared), flashinfer);
    try {
        router->initCapture();
    } catch (const DirtyCudaGraphCaptureError&) {
        // As with the decode runner, destroying any already captured graph
        // during a dirty capture is unsafe. The caller will fail model init.
        (void)router.release();
        throw;
    }
    return router;
}
}  // namespace rtp_llm
#endif

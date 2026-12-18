#include "rtp_llm/cpp/models/PpuFa3PrefillRouter.h"

#if USING_CUDA && defined(USE_PPU) && USE_PPU
#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"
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
    using CudaGraphRunner::CudaGraphRunner;
    ~PpuFa3CaptureRunner() override {
        py::gil_scoped_acquire gil;
        py_instance_ = py::object();
    }
};

std::unique_ptr<GraphBase> capture(const GraphParams& params, const py::object& adapter) {
    return std::unique_ptr<GraphBase>(
        CudaGraphRunner::initializeCapture(std::make_unique<PpuFa3CaptureRunner>(params, adapter)));
}

// Each profile owns a native runner with exactly one token bucket. Consequently
// buffers, events and graph keys are private to the selected request capacity.
class PpuFa3PrefillRouter final: public GraphBase {
public:
    PpuFa3PrefillRouter(const GraphParams& params, const py::object& model, std::vector<PpuFa3Profile> profiles,
                        std::unique_ptr<GraphBase> original):
        GraphBase(model), params_(params), profiles_(std::move(profiles)), original_(std::move(original)) {}

    void initCapture() override {
        runners_.reserve(profiles_.size());
        const auto adapter = py::type::of(original_->py_instance_);
        for (const auto& p : profiles_) {
            GraphParams params = params_;
            params.prefill_capture_seq_lens                   = {p.tokens};
            params.max_context_batch_size                     = static_cast<size_t>(p.requests) + 1;
            params.generation_prefill_cuda_graph_max_requests = p.requests;
            runners_.push_back(capture(params, adapter(py_instance_, p.query_limit)));
            RTP_LLM_LOG_INFO("PPU FA3 graph profile key=%d T=%d R=%d L=%d", p.key, p.tokens, p.requests, p.query_limit);
        }
    }

    bool canRun(const PyModelInputs& inputs, CudaGraphState& state, CudaGraphCheckMode mode) override {
        return runner(select(inputs)).canRun(inputs, state, mode);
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
            RTP_LLM_LOG_INFO("PPU FA3 prefill replay_count=%llu bucket=%d profile_key=%d request_capacity=%d",
                             static_cast<unsigned long long>(count),
                             state.graph_token_capacity,
                             index == profiles_.size() ? 0 : profiles_[index].key,
                             state.graph_request_capacity);
        }
        return outputs;
    }

    void setPositionEncoding(torch::Tensor value) override {
        original_->setPositionEncoding(value);
        for (auto& r : runners_) {
            r->setPositionEncoding(value);
        }
    }

    void setTokenTypeEmbedding(torch::Tensor value) override {
        original_->setTokenTypeEmbedding(value);
        for (auto& r : runners_) {
            r->setTokenTypeEmbedding(value);
        }
    }

    void setInputEmbeddingScalar(float value) override {
        original_->setInputEmbeddingScalar(value);
        for (auto& r : runners_) {
            r->setInputEmbeddingScalar(value);
        }
    }

    bool captureSessionMayBeDirty() const override {
        return original_->captureSessionMayBeDirty()
               || std::any_of(runners_.begin(), runners_.end(), [](const auto& r) { return r->captureSessionMayBeDirty(); });
    }

private:
    // Preparation and replay can interleave across threads. Route from the
    // immutable host lengths each time, never from a shared "last profile".
    size_t select(const PyModelInputs& inputs) const {
        const auto& lengths = inputs.attention_inputs.input_lengths;
        if (!lengths.defined() || !lengths.is_cpu() || lengths.scalar_type() != torch::kInt32
            || lengths.dim() != 1 || !lengths.is_contiguous()
            || lengths.numel() > params_.generation_prefill_cuda_graph_max_requests) {
            return profiles_.size();
        }
        return selectPpuFa3Profile(profiles_, params_.prefill_capture_seq_lens, lengths.data_ptr<int32_t>(),
                                   static_cast<int>(lengths.numel()));
    }

    GraphBase& runner(size_t index) {
        return index == profiles_.size() ? *original_ : *runners_[index];
    }

    // Use the public GraphBase interface: the concrete runner keeps its
    // embedding setter overrides private. Virtual dispatch is unchanged.
    GraphParams                            params_;
    std::vector<PpuFa3Profile>              profiles_;
    std::unique_ptr<GraphBase>              original_;
    std::vector<std::unique_ptr<GraphBase>> runners_;
    std::atomic<uint64_t>                   replay_count_{0};
};

}  // namespace

std::unique_ptr<GraphBase> tryCreatePpuFa3PrefillRouter(const GraphParams& params, const py::object& model) {
    const auto env = [](const char* key) -> std::string_view {
        const char* value = std::getenv(key);
        return value ? value : "";
    };
    const std::string spec(env("PPU_FA3_FULL_PREFILL_GRAPH_PROFILES"));
    if (params.role != CudaGraphRole::GENERATION_PREFILL
        || !ppuFa3ProfilesEnabled(spec,
                                  env("PPU_USE_FA3_FULL_PREFILL_GRAPH"),
                                  env("PPU_USE_FA3_PREFILL"),
                                  params.sequence_parallel_size)) {
        return nullptr;
    }

    py::gil_scoped_acquire gil;
    auto adapter = py::module_::import("rtp_llm.models_py.modules.factory.attention.ppu_impl.fa3_full_prefill")
                       .attr("PpuFa3CaptureModel")(model);
    auto original = capture(params, adapter);
    // Do not even parse PPU-only options if any captured backend opted out.
    if (adapter.attr("supported").ptr() != Py_True) {
        return original;
    }
    GraphParams sorted = params;
    auto& buckets = sorted.prefill_capture_seq_lens;
    std::sort(buckets.begin(), buckets.end());
    buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
    auto profiles = parsePpuFa3Profiles(spec, buckets, params.generation_prefill_cuda_graph_max_requests);
    if (profiles.empty()) {
        return original;
    }
    RTP_LLM_LOG_INFO("PPU FA3 prefill profiles mode=%s count=%zu",
                     spec.empty() || spec == "auto" ? "auto" : "manual",
                     profiles.size());
    auto router = std::make_unique<PpuFa3PrefillRouter>(sorted, model, std::move(profiles), std::move(original));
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

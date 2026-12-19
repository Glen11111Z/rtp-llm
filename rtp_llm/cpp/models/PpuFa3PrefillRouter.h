#pragma once

#if USING_CUDA && defined(USE_PPU) && USE_PPU
#include "rtp_llm/cpp/cuda_graph/cuda_graph_base.h"
#include <memory>

namespace rtp_llm {
// Returns null when disabled. Only generation prefill may opt into this path.
std::unique_ptr<GraphBase>
tryCreatePpuFa3PrefillRouter(const GraphParams& params, const py::object& model, bool reuse_enabled);
bool hasPpuFa3PrefixGraphs(const GraphBase* runner);
}  // namespace rtp_llm
#endif

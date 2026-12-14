#include "rtp_llm/models_py/bindings/cuda/ernie55_moe_op.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "rtp_llm/models_py/bindings/cuda/kernels/ernie55/ernie55_moe_kernels.h"

namespace torch_ext {

namespace {

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & uintptr_t{15}) == 0;
}

inline bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & uintptr_t{3}) == 0;
}

inline int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

inline bool check_tensor_dev_dtype(const torch::Tensor& t, const c10::Device& dev, torch::ScalarType dtype) {
    return t.is_cuda() && t.device() == dev && t.scalar_type() == dtype;
}

inline bool check_moe_device(const torch::Tensor& t, c10::Device& dev, int& dev_idx) {
    if (!t.is_cuda()) {
        return false;
    }
    dev     = t.device();
    dev_idx = dev.index();
    return rtp_llm::ernie55_moe_device_supported(dev_idx);
}

inline bool check_fp8_out(const torch::Tensor& t, const c10::Device& dev, torch::IntArrayRef shape) {
    const int64_t d = static_cast<int64_t>(shape.size());
    if (!check_tensor_dev_dtype(t, dev, torch::kFloat8_e4m3fn) || t.sizes() != shape || t.stride(d - 1) != 1
        || !is_aligned_16(t.data_ptr())) {
        return false;
    }
    for (int64_t i = 0; i < d - 1; ++i) {
        if ((t.stride(i) % 16) != 0) {
            return false;
        }
    }
    return true;
}

inline bool check_scale_i32_out(const torch::Tensor& t, const c10::Device& dev, torch::IntArrayRef shape) {
    return check_tensor_dev_dtype(t, dev, torch::kInt32) && t.sizes() == shape && is_aligned_4(t.data_ptr());
}

}  // namespace

bool ernie55_situ_glu_prob_fp8_quant_2d(const torch::Tensor&                gate_up,
                                        const std::optional<torch::Tensor>& row_probs,
                                        const std::optional<torch::Tensor>& valid_m,
                                        torch::Tensor&                      out_fp8,
                                        torch::Tensor&                      out_scale,
                                        double                              beta,
                                        const std::optional<double>&        beta_lin,
                                        double                              eps,
                                        bool                                scale_ue8m0,
                                        int64_t                             up_col_offset,
                                        int64_t                             size_n,
                                        bool                                use_approx_tanh) {
    c10::Device dev(torch::kCUDA, 0);
    int         dev_idx = -1;
    if (!scale_ue8m0 || gate_up.dim() != 2 || !check_moe_device(gate_up, dev, dev_idx)
        || gate_up.scalar_type() != torch::kBFloat16 || gate_up.stride(1) != 1 || size_n <= 0 || (size_n % 16) != 0) {
        return false;
    }
    const int64_t num_rows   = gate_up.size(0);
    const int64_t up_off     = (up_col_offset > 0) ? up_col_offset : size_n;
    const int64_t num_packed = ceil_div(ceil_div(size_n, 128), 4);
    if (up_off < 0 || (up_off % 8) != 0 || (gate_up.stride(0) % 8) != 0 || gate_up.size(1) < up_off + size_n
        || !is_aligned_16(gate_up.data_ptr()) || !check_fp8_out(out_fp8, dev, {num_rows, size_n})
        || !check_scale_i32_out(out_scale, dev, {num_rows, num_packed})) {
        return false;
    }

    const float* probs_ptr = nullptr;
    int64_t      stride_p  = 0;
    if (row_probs.has_value()) {
        if (!check_tensor_dev_dtype(*row_probs, dev, torch::kFloat32) || row_probs->dim() != 1
            || row_probs->size(0) != num_rows) {
            return false;
        }
        probs_ptr = row_probs->data_ptr<float>();
        stride_p  = row_probs->stride(0);
    }

    const int32_t* valid_m_ptr = nullptr;
    if (valid_m.has_value()) {
        if (!check_tensor_dev_dtype(*valid_m, dev, torch::kInt32) || valid_m->numel() != 1) {
            return false;
        }
        valid_m_ptr = valid_m->data_ptr<int32_t>();
    }
    if (num_rows == 0) {
        return true;
    }

    c10::cuda::CUDAGuard device_guard(dev);
    const int            rc =
        rtp_llm::launch_ernie55_situ_glu_prob_fp8_quant_2d(gate_up.data_ptr(),
                                                           probs_ptr,
                                                           valid_m_ptr,
                                                           out_fp8.data_ptr(),
                                                           out_scale.data_ptr<int32_t>(),
                                                           num_rows,
                                                           size_n,
                                                           up_off,
                                                           gate_up.stride(0),
                                                           stride_p,
                                                           out_fp8.stride(0),
                                                           out_scale.stride(0),
                                                           out_scale.stride(1),
                                                           static_cast<float>(beta),
                                                           beta_lin.has_value(),
                                                           beta_lin.has_value() ? static_cast<float>(*beta_lin) : 0.0f,
                                                           static_cast<float>(eps),
                                                           use_approx_tanh,
                                                           at::cuda::getCurrentCUDAStream(dev_idx));
    TORCH_CHECK(rc == 0, "launch_ernie55_situ_glu_prob_fp8_quant_2d failed with CUDA error ", rc);
    return true;
}

bool ernie55_situ_glu_prob_fp8_quant_masked(const torch::Tensor&         gate_up,
                                            const torch::Tensor&         probs_masked,
                                            const torch::Tensor&         masked_m,
                                            torch::Tensor&               out_fp8,
                                            torch::Tensor&               out_scale,
                                            double                       beta,
                                            const std::optional<double>& beta_lin,
                                            double                       eps,
                                            bool                         scale_ue8m0,
                                            int64_t                      up_col_offset,
                                            int64_t                      size_n,
                                            int64_t                      expected_m,
                                            bool                         use_approx_tanh) {
    c10::Device dev(torch::kCUDA, 0);
    int         dev_idx = -1;
    if (!scale_ue8m0 || gate_up.dim() != 3 || !check_moe_device(gate_up, dev, dev_idx)
        || gate_up.scalar_type() != torch::kBFloat16 || gate_up.stride(2) != 1 || size_n <= 0 || (size_n % 16) != 0) {
        return false;
    }
    const int64_t num_experts = gate_up.size(0);
    const int64_t m_max       = gate_up.size(1);
    const int64_t up_off      = (up_col_offset > 0) ? up_col_offset : size_n;
    const int64_t num_packed  = ceil_div(ceil_div(size_n, 128), 4);
    if (up_off < 0 || (up_off % 8) != 0 || (gate_up.stride(0) % 8) != 0 || (gate_up.stride(1) % 8) != 0
        || gate_up.size(2) < up_off + size_n || !is_aligned_16(gate_up.data_ptr())
        || !check_tensor_dev_dtype(probs_masked, dev, torch::kFloat32)
        || probs_masked.sizes() != torch::IntArrayRef({num_experts, m_max})
        || !check_tensor_dev_dtype(masked_m, dev, torch::kInt32) || masked_m.dim() != 1
        || masked_m.size(0) != num_experts || !check_fp8_out(out_fp8, dev, {num_experts, m_max, size_n})
        || !check_scale_i32_out(out_scale, dev, {num_experts, m_max, num_packed})) {
        return false;
    }
    if (num_experts == 0 || m_max == 0) {
        return true;
    }

    c10::cuda::CUDAGuard device_guard(dev);
    const int            rc = rtp_llm::launch_ernie55_situ_glu_prob_fp8_quant_masked(
        gate_up.data_ptr(),
        probs_masked.data_ptr<float>(),
        masked_m.data_ptr<int32_t>(),
        out_fp8.data_ptr(),
        out_scale.data_ptr<int32_t>(),
        num_experts,
        m_max,
        size_n,
        up_off,
        gate_up.stride(0),
        gate_up.stride(1),
        probs_masked.stride(0),
        probs_masked.stride(1),
        masked_m.stride(0),
        out_fp8.stride(0),
        out_fp8.stride(1),
        out_scale.stride(0),
        out_scale.stride(1),
        out_scale.stride(2),
        static_cast<float>(beta),
        beta_lin.has_value(),
        beta_lin.has_value() ? static_cast<float>(*beta_lin) : 0.0f,
        static_cast<float>(eps),
        expected_m,
        use_approx_tanh,
        at::cuda::getCurrentCUDAStream(dev_idx));
    TORCH_CHECK(rc == 0, "launch_ernie55_situ_glu_prob_fp8_quant_masked failed with CUDA error ", rc);
    return true;
}

bool ernie55_moe_gather_sum_routed(const torch::Tensor& down_out,
                                   const torch::Tensor& slot_row_idx,
                                   torch::Tensor&       routed_out) {
    c10::Device dev(torch::kCUDA, 0);
    int         dev_idx = -1;
    if (down_out.dim() != 2 || slot_row_idx.dim() != 2 || routed_out.dim() != 2
        || !check_moe_device(down_out, dev, dev_idx) || slot_row_idx.device() != dev || routed_out.device() != dev) {
        return false;
    }
    const int64_t total_down_rows = down_out.size(0);
    const int64_t hidden_d        = down_out.size(1);
    const int64_t num_tokens      = slot_row_idx.size(0);
    const int64_t topk            = slot_row_idx.size(1);
    const bool    out_is_fp32     = (routed_out.scalar_type() == torch::kFloat32);
    if (routed_out.size(0) != num_tokens || routed_out.size(1) != hidden_d || topk <= 0 || topk > 64 || hidden_d <= 0
        || (hidden_d % 8) != 0 || down_out.scalar_type() != torch::kBFloat16 || down_out.stride(1) != 1
        || (down_out.stride(0) % 8) != 0 || !is_aligned_16(down_out.data_ptr())
        || slot_row_idx.scalar_type() != torch::kInt32 || slot_row_idx.stride(1) != 1
        || !is_aligned_4(slot_row_idx.data_ptr()) || (!out_is_fp32 && routed_out.scalar_type() != torch::kBFloat16)
        || routed_out.stride(1) != 1 || !is_aligned_16(routed_out.data_ptr())
        || (out_is_fp32 ? ((routed_out.stride(0) % 4) != 0) : ((routed_out.stride(0) % 8) != 0))) {
        return false;
    }
    if (num_tokens == 0) {
        return true;
    }

    c10::cuda::CUDAGuard device_guard(dev);
    const int            rc = rtp_llm::launch_ernie55_moe_gather_sum_routed(down_out.data_ptr(),
                                                                 slot_row_idx.data_ptr<int32_t>(),
                                                                 routed_out.data_ptr(),
                                                                 num_tokens,
                                                                 total_down_rows,
                                                                 hidden_d,
                                                                 topk,
                                                                 down_out.stride(0),
                                                                 slot_row_idx.stride(0),
                                                                 routed_out.stride(0),
                                                                 out_is_fp32,
                                                                 at::cuda::getCurrentCUDAStream(dev_idx));
    TORCH_CHECK(rc == 0, "launch_ernie55_moe_gather_sum_routed failed with CUDA error ", rc);
    return true;
}

bool ernie55_moe_prefill_scatter_tokens(const torch::Tensor& z_fp8,
                                        const torch::Tensor& z_scale,
                                        const torch::Tensor& probs,
                                        const torch::Tensor& local_ids,
                                        const torch::Tensor& slot_intra_off,
                                        const torch::Tensor& expert_starts,
                                        torch::Tensor&       perm_z_fp8,
                                        torch::Tensor&       perm_z_scale,
                                        torch::Tensor&       perm_probs,
                                        torch::Tensor&       slot_row_idx) {
    c10::Device dev(torch::kCUDA, 0);
    int         dev_idx = -1;
    if (!check_moe_device(z_fp8, dev, dev_idx) || z_fp8.dim() != 2 || z_scale.dim() != 2 || probs.dim() != 2
        || local_ids.dim() != 2 || slot_intra_off.dim() != 2 || expert_starts.dim() != 1 || perm_z_fp8.dim() != 2
        || perm_z_scale.dim() != 2 || perm_probs.dim() != 1 || slot_row_idx.dim() != 2 || z_scale.device() != dev
        || probs.device() != dev || local_ids.device() != dev || slot_intra_off.device() != dev
        || expert_starts.device() != dev || perm_z_fp8.device() != dev || perm_z_scale.device() != dev
        || perm_probs.device() != dev || slot_row_idx.device() != dev) {
        return false;
    }

    const int64_t num_tokens        = z_fp8.size(0);
    const int64_t hidden_k          = z_fp8.size(1);
    const int64_t scale_k           = z_scale.size(1);
    const int64_t topk              = probs.size(1);
    const int64_t num_local_experts = expert_starts.size(0);
    const int64_t m_padded          = perm_z_fp8.size(0);
    const bool    scale_is_i32      = (z_scale.scalar_type() == torch::kInt32);
    if (topk <= 0 || topk > 64 || hidden_k <= 0 || (hidden_k % 16) != 0 || scale_k <= 0 || num_local_experts <= 0
        || z_scale.size(0) != num_tokens || probs.size(0) != num_tokens
        || local_ids.sizes() != torch::IntArrayRef({num_tokens, topk})
        || slot_intra_off.sizes() != torch::IntArrayRef({num_tokens, topk})
        || slot_row_idx.sizes() != torch::IntArrayRef({num_tokens, topk})
        || !check_fp8_out(z_fp8, dev, {num_tokens, hidden_k}) || !check_fp8_out(perm_z_fp8, dev, {m_padded, hidden_k})
        || (!scale_is_i32 && z_scale.scalar_type() != torch::kFloat32)
        || perm_z_scale.scalar_type() != z_scale.scalar_type()
        || perm_z_scale.sizes() != torch::IntArrayRef({m_padded, scale_k}) || !is_aligned_4(z_scale.data_ptr())
        || !is_aligned_4(perm_z_scale.data_ptr()) || probs.scalar_type() != torch::kFloat32 || probs.stride(1) != 1
        || perm_probs.scalar_type() != torch::kFloat32 || perm_probs.size(0) != m_padded || perm_probs.stride(0) != 1
        || local_ids.scalar_type() != torch::kInt32 || local_ids.stride(1) != 1
        || slot_intra_off.scalar_type() != torch::kInt32 || slot_intra_off.stride(1) != 1
        || slot_row_idx.scalar_type() != torch::kInt32 || slot_row_idx.stride(1) != 1
        || expert_starts.scalar_type() != torch::kInt32 || expert_starts.stride(0) != 1) {
        return false;
    }
    if (num_tokens == 0) {
        return true;
    }

    c10::cuda::CUDAGuard device_guard(dev);
    const int            rc = rtp_llm::launch_ernie55_moe_prefill_scatter_tokens(z_fp8.data_ptr(),
                                                                      z_scale.data_ptr(),
                                                                      probs.data_ptr<float>(),
                                                                      local_ids.data_ptr<int32_t>(),
                                                                      slot_intra_off.data_ptr<int32_t>(),
                                                                      expert_starts.data_ptr<int32_t>(),
                                                                      perm_z_fp8.data_ptr(),
                                                                      perm_z_scale.data_ptr(),
                                                                      perm_probs.data_ptr<float>(),
                                                                      slot_row_idx.data_ptr<int32_t>(),
                                                                      num_tokens,
                                                                      topk,
                                                                      hidden_k,
                                                                      scale_k,
                                                                      num_local_experts,
                                                                      z_fp8.stride(0),
                                                                      z_scale.stride(0),
                                                                      z_scale.stride(1),
                                                                      probs.stride(0),
                                                                      local_ids.stride(0),
                                                                      slot_intra_off.stride(0),
                                                                      perm_z_fp8.stride(0),
                                                                      perm_z_scale.stride(0),
                                                                      perm_z_scale.stride(1),
                                                                      slot_row_idx.stride(0),
                                                                      scale_is_i32,
                                                                      at::cuda::getCurrentCUDAStream(dev_idx));
    TORCH_CHECK(rc == 0, "launch_ernie55_moe_prefill_scatter_tokens failed with CUDA error ", rc);
    return true;
}

bool ernie55_moe_prefill_count_and_offset(const torch::Tensor& top_indices,
                                          torch::Tensor&       local_ids,
                                          torch::Tensor&       slot_intra_off,
                                          torch::Tensor&       expert_counts,
                                          int64_t              expert_start_id) {
    c10::Device dev(torch::kCUDA, 0);
    int         dev_idx = -1;
    if (!check_moe_device(top_indices, dev, dev_idx) || !top_indices.is_contiguous() || !local_ids.is_contiguous()
        || !slot_intra_off.is_contiguous() || !expert_counts.is_contiguous()
        || top_indices.scalar_type() != torch::kInt32 || !check_tensor_dev_dtype(local_ids, dev, torch::kInt32)
        || !check_tensor_dev_dtype(slot_intra_off, dev, torch::kInt32)
        || !check_tensor_dev_dtype(expert_counts, dev, torch::kInt32) || local_ids.sizes() != top_indices.sizes()
        || slot_intra_off.sizes() != top_indices.sizes() || expert_counts.dim() != 1) {
        return false;
    }
    const int64_t num_local_experts = expert_counts.size(0);
    const int64_t total_entries     = top_indices.numel();
    if (num_local_experts <= 0 || num_local_experts > 4096) {
        return false;
    }
    if (total_entries == 0) {
        return true;
    }

    c10::cuda::CUDAGuard device_guard(dev);
    const int            rc = rtp_llm::launch_ernie55_moe_prefill_count_and_offset(top_indices.data_ptr<int32_t>(),
                                                                        local_ids.data_ptr<int32_t>(),
                                                                        slot_intra_off.data_ptr<int32_t>(),
                                                                        expert_counts.data_ptr<int32_t>(),
                                                                        expert_start_id,
                                                                        num_local_experts,
                                                                        total_entries,
                                                                        at::cuda::getCurrentCUDAStream(dev_idx));
    TORCH_CHECK(rc == 0, "launch_ernie55_moe_prefill_count_and_offset failed with CUDA error ", rc);
    return true;
}

bool ernie55_router_topk_norm_rho(const torch::Tensor& logits_01,
                                  const torch::Tensor& expert_bias,
                                  const torch::Tensor& rho,
                                  torch::Tensor&       probs_out,
                                  torch::Tensor&       top_indices_out,
                                  bool                 topk_norm,
                                  double               norm_eps) {
    c10::Device dev(torch::kCUDA, 0);
    int         dev_idx = -1;
    if (!check_moe_device(logits_01, dev, dev_idx) || logits_01.dim() != 2 || expert_bias.dim() != 1 || rho.dim() != 1
        || probs_out.dim() != 2 || top_indices_out.dim() != 2 || (logits_01.size(1) % 2) != 0) {
        return false;
    }
    const int64_t num_tokens     = logits_01.size(0);
    const int64_t num_experts    = logits_01.size(1) / 2;
    const int64_t topk           = probs_out.size(1);
    const bool    logits_is_bf16 = (logits_01.scalar_type() == torch::kBFloat16);
    if (num_experts <= 0 || num_experts > 512 || topk <= 0 || topk > 32 || topk > num_experts
        || (!logits_is_bf16 && logits_01.scalar_type() != torch::kFloat32) || logits_01.stride(1) != 1
        || !check_tensor_dev_dtype(expert_bias, dev, torch::kFloat32) || expert_bias.size(0) != num_experts
        || expert_bias.stride(0) != 1 || !check_tensor_dev_dtype(rho, dev, torch::kFloat32)
        || rho.size(0) != num_experts || rho.stride(0) != 1 || !check_tensor_dev_dtype(probs_out, dev, torch::kFloat32)
        || probs_out.size(0) != num_tokens || probs_out.stride(1) != 1
        || !check_tensor_dev_dtype(top_indices_out, dev, torch::kInt32)
        || top_indices_out.sizes() != torch::IntArrayRef({num_tokens, topk}) || top_indices_out.stride(1) != 1) {
        return false;
    }
    if (num_tokens == 0) {
        return true;
    }

    c10::cuda::CUDAGuard device_guard(dev);
    const int            rc = rtp_llm::launch_ernie55_router_topk_norm_rho(logits_01.data_ptr(),
                                                                expert_bias.data_ptr<float>(),
                                                                rho.data_ptr<float>(),
                                                                probs_out.data_ptr<float>(),
                                                                top_indices_out.data_ptr<int32_t>(),
                                                                num_tokens,
                                                                num_experts,
                                                                topk,
                                                                logits_01.stride(0),
                                                                probs_out.stride(0),
                                                                top_indices_out.stride(0),
                                                                logits_is_bf16,
                                                                topk_norm,
                                                                static_cast<float>(norm_eps),
                                                                at::cuda::getCurrentCUDAStream(dev_idx));
    TORCH_CHECK(rc == 0, "launch_ernie55_router_topk_norm_rho failed with CUDA error ", rc);
    return true;
}

bool ernie55_ensure_situ_lut_g(double beta) {
    if (!torch::cuda::is_available()) {
        return false;
    }
    int dev_idx = -1;
    if (cudaGetDevice(&dev_idx) != cudaSuccess || !rtp_llm::ernie55_moe_device_supported(dev_idx)) {
        return false;
    }
    return rtp_llm::launch_ernie55_ensure_situ_lut_g(static_cast<float>(beta), at::cuda::getCurrentCUDAStream(dev_idx))
           == 0;
}

}  // namespace torch_ext

#pragma once

#include <torch/extension.h>

#include "rtp_llm/models_py/bindings/cuda/kernels/ernie55_mhc_kernels.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/routing_flash.h"
#ifndef USE_PPU
#include "rtp_llm/models_py/bindings/cuda/cp_row_gather_op.h"
#include "rtp_llm/models_py/bindings/cuda/ernie55_moe_op.h"
#include "rtp_llm/models_py/bindings/cuda/ernie55_vha_op.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/hy4_ihc_decode.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/hy4_indexer_kernels.h"
#endif

namespace torch_ext {

// Model-specific (ERNIE-5.5 / Hy4 / LongCat) op registrations kept out of RegisterBaseBindings.hpp.
inline void registerCommunityModelBindings(py::module& rtp_ops_m) {
    using namespace rtp_llm;
    // Fused LongCat-2.5 router (vendored meituan flashinfer routing_flash.cuh,
    // single-warp variant): softmax over all experts + correction-bias top-k +
    // identity zero-expert semantics with zero_scale output. E=896 only;
    // returns false for unsupported inputs so the caller falls back to Triton.
    rtp_ops_m.def("longcat_routing_flash",
                  &torch_ext::longcat_routing_flash,
                  "Fused LongCat router (softmax+bias+topk+zero_scale); "
                  "returns false if inputs are outside the E=896 specialization",
                  py::arg("input"), py::arg("correction_bias"), py::arg("topk_indices"), py::arg("topk_weights"),
                  py::arg("zero_scale"), py::arg("num_experts_real"), py::arg("routed_scaling_factor"));

    rtp_ops_m.def("ernie55_mhc_decode_epi",
                  &ernie55_mhc_decode_epi,
                  "ERNIE-5.5 mHC Stage-2 RMSNorm + Sinkhorn + FP8 epilogue",
                  py::arg("x"), py::arg("partial"), py::arg("alpha"), py::arg("bias"), py::arg("gamma"),
                  py::arg("normed"), py::arg("fp8_out"), py::arg("scale_out"), py::arg("h_post"), py::arg("h_res"),
                  py::arg("aux_out"), py::arg("aux_col_off"), py::arg("num_splits"), py::arg("sinkhorn_iters"),
                  py::arg("inv_sqrt_k"), py::arg("inv_dim"), py::arg("inv_n"), py::arg("hc_eps"), py::arg("norm_eps"),
                  py::arg("quant_eps"), py::arg("emit_fp8"), py::arg("scale_ue8m0"), py::arg("write_aux"),
                  py::arg("aux_is_f32"), py::arg("use_pdl"));

    rtp_ops_m.def("ernie55_mhc_post_proj_sumsq_singlepass",
                  &ernie55_mhc_post_proj_sumsq_singlepass,
                  "ERNIE-5.5 mHC single-pass prefill Stage-1",
                  py::arg("x"), py::arg("h_res_in"), py::arg("h_post_in"), py::arg("y"), py::arg("mapping"),
                  py::arg("mapping_bmm"), py::arg("out"), py::arg("partial"), py::arg("num_splits"),
                  py::arg("use_pdl"));
#ifndef USE_PPU
    rtp_ops_m.def("ernie55_situ_glu_prob_fp8_quant_2d",
                  &torch_ext::ernie55_situ_glu_prob_fp8_quant_2d,
                  "ERNIE-5.5 AOT fused SiTU-GLU (+prob) 1x128 UE8M0 FP8 quant (2D contiguous)",
                  py::arg("gate_up"), py::arg("row_probs") = std::nullopt, py::arg("valid_m") = std::nullopt,
                  py::arg("out_fp8"), py::arg("out_scale"), py::arg("beta") = 4.0, py::arg("beta_lin") = std::nullopt,
                  py::arg("eps") = 1e-10, py::arg("scale_ue8m0") = true, py::arg("up_col_offset") = 0,
                  py::arg("size_n") = 0, py::arg("use_approx_tanh") = false);
    rtp_ops_m.def("ernie55_situ_glu_prob_fp8_quant_masked",
                  &torch_ext::ernie55_situ_glu_prob_fp8_quant_masked,
                  "ERNIE-5.5 AOT fused SiTU-GLU + prob 1x128 UE8M0 FP8 quant (3D masked)",
                  py::arg("gate_up"), py::arg("probs_masked"), py::arg("masked_m"), py::arg("out_fp8"),
                  py::arg("out_scale"), py::arg("beta") = 4.0, py::arg("beta_lin") = std::nullopt,
                  py::arg("eps") = 1e-10, py::arg("scale_ue8m0") = true, py::arg("up_col_offset") = 0,
                  py::arg("size_n") = 0, py::arg("expected_m") = 0, py::arg("use_approx_tanh") = false);
    rtp_ops_m.def("ernie55_moe_gather_sum_routed",
                  &torch_ext::ernie55_moe_gather_sum_routed,
                  "ERNIE-5.5 AOT MoE gather and sum routed outputs",
                  py::arg("down_out"), py::arg("slot_row_idx"), py::arg("routed_out"));
    rtp_ops_m.def("ernie55_router_topk_norm_rho",
                  &torch_ext::ernie55_router_topk_norm_rho,
                  "ERNIE-5.5 AOT fused split-feature router sigmoid + bias + topk + norm + rho",
                  py::arg("logits_01"), py::arg("expert_bias"), py::arg("rho"), py::arg("probs_out"),
                  py::arg("top_indices_out"), py::arg("topk_norm") = true, py::arg("norm_eps") = 1e-20);
    rtp_ops_m.def("ernie55_moe_prefill_scatter_tokens",
                  &torch_ext::ernie55_moe_prefill_scatter_tokens,
                  "ERNIE-5.5 AOT MoE prefill token scatter",
                  py::arg("z_fp8"), py::arg("z_scale"), py::arg("probs"), py::arg("local_ids"),
                  py::arg("slot_intra_off"), py::arg("expert_starts"), py::arg("perm_z_fp8"), py::arg("perm_z_scale"),
                  py::arg("perm_probs"), py::arg("slot_row_idx"));
    rtp_ops_m.def("ernie55_moe_prefill_count_and_offset",
                  &torch_ext::ernie55_moe_prefill_count_and_offset,
                  "ERNIE-5.5 AOT MoE prefill expert histogram and deterministic offset",
                  py::arg("top_indices"), py::arg("local_ids"), py::arg("slot_intra_off"), py::arg("expert_counts"),
                  py::arg("expert_start_id"));
    rtp_ops_m.def("ernie55_ensure_situ_lut_g",
                  &torch_ext::ernie55_ensure_situ_lut_g,
                  "Pre-warm ERNIE-5.5 SiTU BF16 LUT outside CUDA Graph capture",
                  py::arg("beta") = 4.0);
    rtp_ops_m.def("ernie55_vha_inv_rope_fp8_quant",
                  &torch_ext::ernie55_vha_inv_rope_fp8_quant,
                  "ERNIE-5.5 fused VHA postmix + inverse RoPE + 1x128 FP8 quant",
                  py::arg("o"), py::arg("vha_mix"), py::arg("freqs_ri"), py::arg("pos_i32"), py::arg("nope_dim"),
                  py::arg("n_groups"), py::arg("q_len_per_freq"), py::arg("eps"), py::arg("is_identity"),
                  py::arg("use_pos_table"), py::arg("scale_ue8m0"), py::arg("group_major_m_buf"),
                  py::arg("out_fp8_gmk") = py::none(), py::arg("out_scale_gmk") = py::none());
    rtp_ops_m.def("ernie55_vha_sigmoid_gate_mul_fp8_quant",
                  &torch_ext::ernie55_vha_sigmoid_gate_mul_fp8_quant,
                  "ERNIE-5.5 fused VHA postmix + sigmoid gate + 1x128 FP8 quant",
                  py::arg("o"), py::arg("vha_mix"), py::arg("gate_raw"), py::arg("eps"), py::arg("is_identity"),
                  py::arg("scale_ue8m0"), py::arg("out_fp8") = py::none(), py::arg("out_scale") = py::none());
    rtp_ops_m.def("ernie55_sigmoid_gate_mul_fp8_quant",
                  &torch_ext::ernie55_sigmoid_gate_mul_fp8_quant,
                  "ERNIE-5.5 fused sigmoid gate multiply + 1x128 FP8 quant",
                  py::arg("z_in"), py::arg("gate_raw"), py::arg("k_dim"), py::arg("r_dim"), py::arg("eps"),
                  py::arg("scale_ue8m0"), py::arg("z_is_gmr"), py::arg("out_fp8") = py::none(),
                  py::arg("out_scale") = py::none());
    rtp_ops_m.def("ernie55_h_q_norm_rope",
                  &torch_ext::ernie55_h_q_norm_rope,
                  "ERNIE-5.5 H-layer fused Q RMSNorm + tail-64 forward RoPE",
                  py::arg("q_raw"), py::arg("pos_i32"), py::arg("freqs_ri"), py::arg("norm_eps"));
    rtp_ops_m.def("ernie55_cp_row_gather",
                  &torch_ext::ernie55_cp_row_gather,
                  "ERNIE-5.5 vectorized 128-bit CP row gather",
                  py::arg("src"), py::arg("indices"), py::arg("out") = py::none());
    rtp_ops_m.def("ernie55_h_comp_pool_chunk",
                  &torch_ext::ernie55_h_comp_pool_chunk,
                  "ERNIE-5.5 H-layer fused compressed pool attention + RMSNorm + tail-64 forward RoPE",
                  py::arg("req_start_q_i32"), py::arg("req_prefix_i32"), py::arg("req_seq_end_i32"),
                  py::arg("state_new"), py::arg("comp_norm_w"), py::arg("freqs_ri"), py::arg("state_pool_f32"),
                  py::arg("state_bt"), py::arg("hca_pool_bf16"), py::arg("hca_bt"), py::arg("batch_size"),
                  py::arg("max_new_blocks"), py::arg("st_tpb"), py::arg("st_eb"), py::arg("st_stride_f32"),
                  py::arg("hca_tpb"), py::arg("hca_eb"), py::arg("hca_stride_bf16"), py::arg("norm_eps"));
    rtp_ops_m.def(
        "ernie55_h_comp_pool_write",
        &torch_ext::ernie55_h_comp_pool_write,
        "ERNIE-5.5 H-layer ring decode completed-block compressed pool write + RMSNorm + tail-64 forward RoPE",
                  py::arg("req_prefix_i32"), py::arg("req_seq_end_i32"), py::arg("comp_norm_w"), py::arg("freqs_ri"),
                  py::arg("state_pool_f32"), py::arg("state_bt"), py::arg("hca_pool_bf16"), py::arg("hca_bt"),
                  py::arg("batch_size"), py::arg("st_tpb"), py::arg("st_eb"), py::arg("st_stride_f32"),
                  py::arg("hca_tpb"), py::arg("hca_eb"), py::arg("hca_stride_bf16"), py::arg("norm_eps"));
    rtp_ops_m.def("ernie55_padded_copy_2d",
                  &torch_ext::ernie55_padded_copy_2d,
                  "ERNIE-5.5 DSpARK padded 2D int32 copy/zero-fill",
                  py::arg("dst"), py::arg("src"), py::arg("rows"), py::arg("cols"));
    rtp_ops_m.def("ernie55_update_decode_graph_meta",
                  &torch_ext::ernie55_update_decode_graph_meta,
                  "ERNIE-5.5 AOT CUDA graph decode/target-verify metadata update",
                  py::arg("lengths_dev"), py::arg("primary_bt"), py::arg("positions_i32"), py::arg("doc_ids_i32"),
                  py::arg("req_start_q_i32"), py::arg("req_len_q_i32"), py::arg("req_prefix_i32"),
                  py::arg("req_seq_end_i32"), py::arg("h_indices_i32"), py::arg("h_topk_len_i32"),
                  py::arg("d_remote_lens_i32"), py::arg("d_zero_offsets_i32"), py::arg("src_bts"), py::arg("dst_bts"),
                  py::arg("batch_size"), py::arg("src_bs"), py::arg("q_len"), py::arg("h_win_cap"),
                  py::arg("h_req_kv_stride"), py::arg("k_h_pad64"), py::arg("is_target_verify"), py::arg("copy_bt"),
                  py::arg("check_primary_bt_live"));
    rtp_ops_m.def("ernie55_update_draft_prefill_graph_meta",
                  &torch_ext::ernie55_update_draft_prefill_graph_meta,
                  "ERNIE-5.5 AOT CUDA graph draft-prefill metadata update",
                  py::arg("prefix_lengths_dev"), py::arg("input_lengths_dev"), py::arg("primary_bt"),
                  py::arg("positions_i32"), py::arg("doc_ids_i32"), py::arg("req_start_q_i32"),
                  py::arg("req_len_q_i32"), py::arg("req_prefix_i32"), py::arg("req_seq_end_i32"),
                  py::arg("d_remote_lens_i32"), py::arg("d_zero_offsets_i32"), py::arg("src_bts"), py::arg("dst_bts"),
                  py::arg("batch_size"), py::arg("src_bs"), py::arg("q_len"));
    rtp_ops_m.def("ernie55_h_kv_state_write",
                  &torch_ext::ernie55_h_kv_state_write,
                  "Fused H-attention KV norm + RoPE + optional comp APE + optional direct pool write",
                  py::arg("kv_raw"), py::arg("kv_norm_w"), py::arg("comp_raw"), py::arg("comp_ape_f32"),
                  py::arg("pos_ids"), py::arg("doc_ids"), py::arg("req_seq_end"), py::arg("freqs_ri"),
                  py::arg("kv_rot_out"), py::arg("state_out"), py::arg("swa_pool_bf16"), py::arg("swa_bt"),
                  py::arg("state_pool_f32"), py::arg("state_bt"), py::arg("rope_max_len"), py::arg("swa_tpb"),
                  py::arg("swa_eb"), py::arg("swa_blk_stride_bf16"), py::arg("state_tpb"), py::arg("state_eb"),
                  py::arg("state_blk_stride_f32"), py::arg("norm_eps"), py::arg("has_comp"), py::arg("emit_state_out"),
                  py::arg("write_pools_direct"));
    rtp_ops_m.def("ernie55_h_kv_gather",
                  &torch_ext::ernie55_h_kv_gather,
                  "Vectorized H-attention KV table gather from SWA pool, incoming KV, and HCA pool",
                  py::arg("swa_pool_bf16"), py::arg("swa_bt"), py::arg("hca_pool_bf16"), py::arg("hca_bt"),
                  py::arg("kv_write_src"), py::arg("req_start_q"), py::arg("req_len_q"), py::arg("req_prefix"),
                  py::arg("req_seq_end"), py::arg("req_h_tok_base"), py::arg("req_h_blk_base"), py::arg("kv_tbl"),
                  py::arg("batch_size"), py::arg("max_rows"), py::arg("swa_tpb"), py::arg("swa_eb"),
                  py::arg("swa_blk_stride_bf16"), py::arg("hca_tpb"), py::arg("hca_eb"), py::arg("hca_blk_stride_bf16"),
                  py::arg("h_win_cap"), py::arg("h_req_kv_stride"), py::arg("has_comp"), py::arg("is_fixed_stride"));
    rtp_ops_m.def("hy4_ihc_cuda_available",
                  &torch_ext::hy4_ihc_cuda_available,
                  "Whether SM100/SM103 Hy4 iHC fused CUDA kernels are available on target device",
                  py::arg("device_id") = -1);
    rtp_ops_m.def("hy4_ihc_combine_pre_mix_rmsnorm",
                  &torch_ext::hy4_ihc_combine_pre_mix_rmsnorm,
                  "Fused SM100+ Hy4 iHC post-norm/combine + pre-mix + RMSNorm + optional UE8M0",
                  py::arg("op_mode"), py::arg("aux"), py::arg("res"), py::arg("post_prev"), py::arg("post_w_opt"),
                  py::arg("post_eps"), py::arg("fn"), py::arg("scale"), py::arg("base"), py::arg("gamma"),
                  py::arg("post_out"), py::arg("hidden_out"), py::arg("q_fp8_opt"), py::arg("q_s_opt"),
                  py::arg("aligned_m"), py::arg("magnitude"), py::arg("norm_eps"), py::arg("hc_eps"),
                  py::arg("rms_eps"), py::arg("out_rows"), py::arg("algo_mode") = 0);
    rtp_ops_m.def("hy4_indexer_cuda_available",
                  &torch_ext::hy4_indexer_cuda_available,
                  "Whether SM100/SM103 Hy4 indexer CUDA/TMA kernels are available on target device",
                  py::arg("device_id") = -1);
    rtp_ops_m.def("hy4_indexer_cache_update",
                  &torch_ext::hy4_indexer_cache_update,
                  "CUDA-Graph-safe incremental paged group-key cache scan and dirty-block pooler",
                  py::arg("src_flat"), py::arg("table"), py::arg("query_group_index"), py::arg("write_starts_opt"),
                  py::arg("gk_buf"), py::arg("block_tags"), py::arg("pending_need"), py::arg("dirty_list"),
                  py::arg("dirty_meta"), py::arg("wvu_f16"), py::arg("wgu_f16"), py::arg("ape"), py::arg("key_norm"),
                  py::arg("pos_opt"), py::arg("rope_inv_opt"), py::arg("rope_plane_opt"), py::arg("scale_g"),
                  py::arg("eps_v"), py::arg("seq"), py::arg("row_stride"), py::arg("n_blocks"), py::arg("n_groups"),
                  py::arg("weight_sig"), py::arg("force_repool_all") = false);
    rtp_ops_m.def("hy4_pool_groups_rope_cuda",
                  &torch_ext::hy4_pool_groups_rope_cuda,
                  "Persistent SM100+ Tensor-Core Hy4 group pooler + M-RoPE",
                  py::arg("src"), py::arg("table_opt"), py::arg("wvu_f16"), py::arg("wgu_f16"), py::arg("ape"),
                  py::arg("key_norm"), py::arg("g_cos_opt"), py::arg("g_sin_opt"), py::arg("out"), py::arg("scale_g"),
                  py::arg("eps_v"), py::arg("B"), py::arg("n_groups"), py::arg("k_stride"), py::arg("seq"),
                  py::arg("row_stride"), py::arg("n_blocks"));
    rtp_ops_m.def("hy4_tma_mqa_logits_cuda",
                  &torch_ext::hy4_tma_mqa_logits_cuda,
                  "Direct-paged & contiguous SM100+ TMA MQA logits kernel",
                  py::arg("query"), py::arg("keys_buf"), py::arg("table_opt"), py::arg("weights"), py::arg("row_lens"),
                  py::arg("q_cos_opt"), py::arg("q_sin_opt"), py::arg("out"), py::arg("head_scale"), py::arg("B"),
                  py::arg("S"), py::arg("n_groups"), py::arg("seq"), py::arg("skip_oob_fill"),
                  py::arg("algo_mode") = 0);
#endif  // !USE_PPU
}

}  // namespace torch_ext

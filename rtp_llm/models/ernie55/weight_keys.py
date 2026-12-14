"""ERNIE-5.5 model-private weight keys and TP split strategies."""

from rtp_llm.utils.model_weight import (
    W,
    sp_id,
)


class ErnieW:
    """Model-private weight keys for ErnieW."""

    ernie_attn_q_down_w = "ernie.attn.q_down.weight"
    ernie_attn_q_down_s = "ernie.attn.q_down.weight_scale_inv"
    ernie_attn_q_up_w = "ernie.attn.q_up.weight"
    ernie_attn_q_up_s = "ernie.attn.q_up.weight_scale_inv"
    ernie_attn_kv_w = "ernie.attn.kv.weight"
    ernie_attn_kv_s = "ernie.attn.kv.weight_scale_inv"
    ernie_attn_q_norm = "ernie.attn.q_norm.weight"
    ernie_attn_kv_norm = "ernie.attn.kv_norm.weight"
    ernie_attn_sink = "ernie.attn.attn_sink"
    ernie_compressor_wkv = "ernie.compressor.wkv.weight"
    ernie_compressor_wgate = "ernie.compressor.wgate.weight"
    ernie_compressor_norm = "ernie.compressor.norm.weight"
    ernie_compressor_ape = "ernie.compressor.ape"
    ernie_attn_gate_w = "ernie.attn.gate.weight"
    ernie_attn_gate_s = "ernie.attn.gate.weight_scale_inv"
    ernie_vha_u = "ernie.attn.vha_postmix_U"
    ernie_vha_v = "ernie.attn.vha_postmix_V"
    ernie_attn_ogroup_w = "ernie.attn.o_group.weight"
    ernie_attn_ogroup_s = "ernie.attn.o_group.weight_scale_inv"
    ernie_attn_o_w = "ernie.attn.o.weight"
    ernie_attn_o_s = "ernie.attn.o.weight_scale_inv"
    ernie_attn_q_a_w = "ernie.attn.q_a.weight"
    ernie_attn_q_a_s = "ernie.attn.q_a.weight_scale_inv"
    ernie_attn_q_b_w = "ernie.attn.q_b.weight"
    ernie_attn_q_b_s = "ernie.attn.q_b.weight_scale_inv"
    ernie_attn_qa_norm = "ernie.attn.qa_norm.weight"
    ernie_attn_kv_a_w = "ernie.attn.kv_a.weight"
    ernie_attn_kv_a_s = "ernie.attn.kv_a.weight_scale_inv"
    ernie_attn_kv_b_w = "ernie.attn.kv_b.weight"
    ernie_attn_kv_b_s = "ernie.attn.kv_b.weight_scale_inv"
    ernie_attn_kva_norm = "ernie.attn.kva_norm.weight"
    ernie_attn_softmax_offset = "ernie.attn.softmax_offset"
    ernie_indexer_wq_b_w = "ernie.indexer.wq_b.weight"
    ernie_indexer_wq_b_s = "ernie.indexer.wq_b.weight_scale_inv"
    ernie_indexer_wk = "ernie.indexer.wk.weight"
    ernie_indexer_k_norm_w = "ernie.indexer.k_norm.weight"
    ernie_indexer_k_norm_b = "ernie.indexer.k_norm.bias"
    ernie_indexer_weights_proj_w = "ernie.indexer.weights_proj.weight"
    ernie_hc_attn_alpha_pre = "ernie.hc.attn.alpha_pre"
    ernie_hc_attn_alpha_post = "ernie.hc.attn.alpha_post"
    ernie_hc_attn_alpha_res = "ernie.hc.attn.alpha_res"
    ernie_hc_attn_bias = "ernie.hc.attn.bias"
    ernie_hc_attn_mapping = "ernie.hc.attn.mapping_proj.weight"
    ernie_hc_ffn_alpha_pre = "ernie.hc.ffn.alpha_pre"
    ernie_hc_ffn_alpha_post = "ernie.hc.ffn.alpha_post"
    ernie_hc_ffn_alpha_res = "ernie.hc.ffn.alpha_res"
    ernie_hc_ffn_bias = "ernie.hc.ffn.bias"
    ernie_hc_ffn_mapping = "ernie.hc.ffn.mapping_proj.weight"
    ernie_router_w = "ernie.moe.gate.weight"
    ernie_router_w1 = "ernie.moe.gate.weight_1"
    ernie_router_bias = "ernie.moe.e_score_correction_bias"
    ernie_router_rho = "ernie.moe.routed_scaling_factor_param"
    ernie_moe_fc1_latent_w = "ernie.moe.fc1_latent.weight"
    ernie_moe_fc1_latent_s = "ernie.moe.fc1_latent.weight_scale_inv"
    ernie_moe_fc2_latent_w = "ernie.moe.fc2_latent.weight"
    ernie_moe_fc2_latent_s = "ernie.moe.fc2_latent.weight_scale_inv"
    ernie_moe_latent_norm = "ernie.moe.latent_norm.weight"
    ernie_routed_w1_w = "ernie.moe.routed.w1.weight"
    ernie_routed_w1_s = "ernie.moe.routed.w1.weight_scale_inv"
    ernie_routed_w1_s2 = "ernie.moe.routed.w1.weight_scale_2"
    ernie_routed_w1_i_s = "ernie.moe.routed.w1.input_scale"
    ernie_routed_w2_w = "ernie.moe.routed.w2.weight"
    ernie_routed_w2_s = "ernie.moe.routed.w2.weight_scale_inv"
    ernie_routed_w2_s2 = "ernie.moe.routed.w2.weight_scale_2"
    ernie_routed_w2_i_s = "ernie.moe.routed.w2.input_scale"
    ernie_routed_w3_w = "ernie.moe.routed.w3.weight"
    ernie_routed_w3_s = "ernie.moe.routed.w3.weight_scale_inv"
    ernie_routed_w3_s2 = "ernie.moe.routed.w3.weight_scale_2"
    ernie_routed_w3_i_s = "ernie.moe.routed.w3.input_scale"
    ernie_shared_w1_w = "ernie.moe.shared.w1.weight"
    ernie_shared_w1_s = "ernie.moe.shared.w1.weight_scale_inv"
    ernie_shared_w2_w = "ernie.moe.shared.w2.weight"
    ernie_shared_w2_s = "ernie.moe.shared.w2.weight_scale_inv"
    ernie_shared_w3_w = "ernie.moe.shared.w3.weight"
    ernie_shared_w3_s = "ernie.moe.shared.w3.weight_scale_inv"
    ernie_hc_head_base = "ernie.hc_head_base"
    ernie_hc_head_fn = "ernie.hc_head_fn"
    ernie_hc_head_scale = "ernie.hc_head_scale"
    ernie_multimax_ranges = "ernie.multimax_ranges"
    ernie_multimax_ts = "ernie.multimax_ts"
    ernie_ffn_w1_w = "ernie.ffn.w1.weight"
    ernie_ffn_w1_s = "ernie.ffn.w1.weight_scale_inv"
    ernie_ffn_w2_w = "ernie.ffn.w2.weight"
    ernie_ffn_w2_s = "ernie.ffn.w2.weight_scale_inv"
    ernie_ffn_w3_w = "ernie.ffn.w3.weight"
    ernie_ffn_w3_s = "ernie.ffn.w3.weight_scale_inv"
    ernie_mtp_enorm = "ernie.mtp.enorm.weight"
    ernie_mtp_hnorm = "ernie.mtp.hnorm.weight"
    ernie_mtp_shared_head_norm = "ernie.mtp.shared_head_norm.weight"
    ernie_mtp_e_proj_w = "ernie.mtp.e_proj.weight"
    ernie_mtp_e_proj_s = "ernie.mtp.e_proj.weight_scale_inv"
    ernie_mtp_h_proj_w = "ernie.mtp.h_proj.weight"
    ernie_mtp_h_proj_s = "ernie.mtp.h_proj.weight_scale_inv"
    ernie_mtp_hc_head_base = "ernie.mtp.hc_head_base"
    ernie_mtp_hc_head_fn = "ernie.mtp.hc_head_fn"
    ernie_mtp_hc_head_scale = "ernie.mtp.hc_head_scale"
    ernie_indexer_gate_w = "ernie.indexer.gate.weight"
    ernie_indexer_gate_bias = "ernie.indexer.gate.bias"
    ernie_dspark_fc_w = "ernie.dspark.fc.weight"
    ernie_dspark_fc_s = "ernie.dspark.fc.weight_scale_inv"
    ernie_dspark_confidence_w = "ernie.dspark.confidence_proj.weight"


W.gpt_style_tp_strategy.update(
    {
        ErnieW.ernie_attn_q_down_w: sp_id,
        ErnieW.ernie_attn_q_down_s: sp_id,
        ErnieW.ernie_attn_q_up_w: sp_id,
        ErnieW.ernie_attn_q_up_s: sp_id,
        ErnieW.ernie_attn_kv_w: sp_id,
        ErnieW.ernie_attn_kv_s: sp_id,
        ErnieW.ernie_attn_q_norm: sp_id,
        ErnieW.ernie_attn_kv_norm: sp_id,
        ErnieW.ernie_attn_sink: sp_id,
        ErnieW.ernie_compressor_wkv: sp_id,
        ErnieW.ernie_compressor_wgate: sp_id,
        ErnieW.ernie_compressor_norm: sp_id,
        ErnieW.ernie_compressor_ape: sp_id,
        ErnieW.ernie_attn_gate_w: sp_id,
        ErnieW.ernie_attn_gate_s: sp_id,
        ErnieW.ernie_vha_u: sp_id,
        ErnieW.ernie_vha_v: sp_id,
        ErnieW.ernie_attn_ogroup_w: sp_id,
        ErnieW.ernie_attn_ogroup_s: sp_id,
        ErnieW.ernie_attn_o_w: sp_id,
        ErnieW.ernie_attn_o_s: sp_id,
        ErnieW.ernie_attn_q_a_w: sp_id,
        ErnieW.ernie_attn_q_a_s: sp_id,
        ErnieW.ernie_attn_q_b_w: sp_id,
        ErnieW.ernie_attn_q_b_s: sp_id,
        ErnieW.ernie_attn_qa_norm: sp_id,
        ErnieW.ernie_attn_kv_a_w: sp_id,
        ErnieW.ernie_attn_kv_a_s: sp_id,
        ErnieW.ernie_attn_kv_b_w: sp_id,
        ErnieW.ernie_attn_kv_b_s: sp_id,
        ErnieW.ernie_attn_kva_norm: sp_id,
        ErnieW.ernie_attn_softmax_offset: sp_id,
        ErnieW.ernie_indexer_wq_b_w: sp_id,
        ErnieW.ernie_indexer_wq_b_s: sp_id,
        ErnieW.ernie_indexer_wk: sp_id,
        ErnieW.ernie_indexer_k_norm_w: sp_id,
        ErnieW.ernie_indexer_k_norm_b: sp_id,
        ErnieW.ernie_indexer_weights_proj_w: sp_id,
        ErnieW.ernie_hc_attn_alpha_pre: sp_id,
        ErnieW.ernie_hc_attn_alpha_post: sp_id,
        ErnieW.ernie_hc_attn_alpha_res: sp_id,
        ErnieW.ernie_hc_attn_bias: sp_id,
        ErnieW.ernie_hc_attn_mapping: sp_id,
        ErnieW.ernie_hc_ffn_alpha_pre: sp_id,
        ErnieW.ernie_hc_ffn_alpha_post: sp_id,
        ErnieW.ernie_hc_ffn_alpha_res: sp_id,
        ErnieW.ernie_hc_ffn_bias: sp_id,
        ErnieW.ernie_hc_ffn_mapping: sp_id,
        ErnieW.ernie_router_w: sp_id,
        ErnieW.ernie_router_w1: sp_id,
        ErnieW.ernie_router_bias: sp_id,
        ErnieW.ernie_router_rho: sp_id,
        ErnieW.ernie_moe_fc1_latent_w: sp_id,
        ErnieW.ernie_moe_fc1_latent_s: sp_id,
        ErnieW.ernie_moe_fc2_latent_w: sp_id,
        ErnieW.ernie_moe_fc2_latent_s: sp_id,
        ErnieW.ernie_moe_latent_norm: sp_id,
        ErnieW.ernie_routed_w1_w: sp_id,
        ErnieW.ernie_routed_w1_s: sp_id,
        ErnieW.ernie_routed_w1_s2: sp_id,
        ErnieW.ernie_routed_w1_i_s: sp_id,
        ErnieW.ernie_routed_w2_w: sp_id,
        ErnieW.ernie_routed_w2_s: sp_id,
        ErnieW.ernie_routed_w2_s2: sp_id,
        ErnieW.ernie_routed_w2_i_s: sp_id,
        ErnieW.ernie_routed_w3_w: sp_id,
        ErnieW.ernie_routed_w3_s: sp_id,
        ErnieW.ernie_routed_w3_s2: sp_id,
        ErnieW.ernie_routed_w3_i_s: sp_id,
        ErnieW.ernie_shared_w1_w: sp_id,
        ErnieW.ernie_shared_w1_s: sp_id,
        ErnieW.ernie_shared_w2_w: sp_id,
        ErnieW.ernie_shared_w2_s: sp_id,
        ErnieW.ernie_shared_w3_w: sp_id,
        ErnieW.ernie_shared_w3_s: sp_id,
        ErnieW.ernie_hc_head_base: sp_id,
        ErnieW.ernie_hc_head_fn: sp_id,
        ErnieW.ernie_hc_head_scale: sp_id,
        ErnieW.ernie_multimax_ranges: sp_id,
        ErnieW.ernie_multimax_ts: sp_id,
        ErnieW.ernie_ffn_w1_w: sp_id,
        ErnieW.ernie_ffn_w1_s: sp_id,
        ErnieW.ernie_ffn_w2_w: sp_id,
        ErnieW.ernie_ffn_w2_s: sp_id,
        ErnieW.ernie_ffn_w3_w: sp_id,
        ErnieW.ernie_ffn_w3_s: sp_id,
        ErnieW.ernie_mtp_enorm: sp_id,
        ErnieW.ernie_mtp_hnorm: sp_id,
        ErnieW.ernie_mtp_shared_head_norm: sp_id,
        ErnieW.ernie_mtp_e_proj_w: sp_id,
        ErnieW.ernie_mtp_e_proj_s: sp_id,
        ErnieW.ernie_mtp_h_proj_w: sp_id,
        ErnieW.ernie_mtp_h_proj_s: sp_id,
        ErnieW.ernie_mtp_hc_head_base: sp_id,
        ErnieW.ernie_mtp_hc_head_fn: sp_id,
        ErnieW.ernie_mtp_hc_head_scale: sp_id,
        ErnieW.ernie_indexer_gate_w: sp_id,
        ErnieW.ernie_indexer_gate_bias: sp_id,
        ErnieW.ernie_dspark_fc_w: sp_id,
        ErnieW.ernie_dspark_fc_s: sp_id,
        ErnieW.ernie_dspark_confidence_w: sp_id,
    }
)

"""Hy4-Flash / DFLY model-private weight keys and TP split strategies."""

from rtp_llm.utils.model_weight import (
    W,
    sp_0,
    sp_id,
    sp_neg1,
)


class Hy4W:
    """Model-private weight keys for Hy4W."""

    hy4_attn_sink = "hy4.self_attention.sink"
    hy4_post_proj_norm = "hy4.self_attention.post_proj_norm"
    hy4_q_a_w = "hy4.self_attention.q_a_weight"
    hy4_kv_a_w = "hy4.self_attention.kv_a_weight"
    hy4_indexer_wq = "hy4.self_attention.indexer.query_weight"
    hy4_indexer_head_w = "hy4.self_attention.indexer.head_weight"
    hy4_indexer_wk = "hy4.self_attention.indexer.token_key_weight"
    hy4_indexer_token_norm = "hy4.self_attention.indexer.token_key_norm"
    hy4_indexer_kv_proj = "hy4.self_attention.indexer.key_value_weight"
    hy4_indexer_kgate = "hy4.self_attention.indexer.key_gate_weight"
    hy4_indexer_key_norm = "hy4.self_attention.indexer.key_norm"
    hy4_indexer_key_norm_b = "hy4.self_attention.indexer.key_norm_bias"
    hy4_indexer_ape = "hy4.self_attention.indexer.intra_group_ape"
    hy4_hc_attn_fn = "hy4.hc.attn.fn"
    hy4_hc_attn_base = "hy4.hc.attn.base"
    hy4_hc_attn_scale = "hy4.hc.attn.scale"
    hy4_hc_ffn_fn = "hy4.hc.ffn.fn"
    hy4_hc_ffn_base = "hy4.hc.ffn.base"
    hy4_hc_ffn_scale = "hy4.hc.ffn.scale"
    hy4_hc_head_fn = "hy4.hc_head.fn"
    hy4_hc_head_base = "hy4.hc_head.base"
    hy4_hc_head_scale = "hy4.hc_head.scale"
    hy4_routed_expert_down_w = "hy4.moe.routed_expert_down_weight"
    hy4_routed_expert_up_w = "hy4.moe.routed_expert_up_weight"
    hy4_shared_w1 = "hy4.moe.shared_w1_weight"
    hy4_shared_w2 = "hy4.moe.shared_w2_weight"
    hy4_shared_w3 = "hy4.moe.shared_w3_weight"
    hy4_moe_norm = "hy4.moe.combine_output_norm"
    hy4_post_fc2_norm = "hy4.ffn.post_fc2_norm"
    hy4_kv_kc = "hy4.self_attention.mla.kc_weight"
    hy4_kv_vc = "hy4.self_attention.mla.vc_weight"
    hy4_dfly_fusion_eh_proj = "hy4.dfly.mtp_fusion.eh_proj.weight"
    hy4_dfly_fusion_enorm = "hy4.dfly.mtp_fusion.enorm.weight"
    hy4_dfly_fusion_hnorm = "hy4.dfly.mtp_fusion.hnorm.weight"
    hy4_dfly_fusion_gate = "hy4.dfly.mtp_fusion.gate"
    hy4_dfly_corr_gate = "hy4.dfly.hidden_correction.gate_proj.weight"
    hy4_dfly_corr_gate_s = "hy4.dfly.hidden_correction.gate_proj.scale"
    hy4_dfly_corr_up = "hy4.dfly.hidden_correction.up_proj.weight"
    hy4_dfly_corr_up_s = "hy4.dfly.hidden_correction.up_proj.scale"
    hy4_dfly_corr_down = "hy4.dfly.hidden_correction.down_proj.weight"
    hy4_dfly_corr_down_s = "hy4.dfly.hidden_correction.down_proj.scale"
    hy4_dfly_corr_hidden_norm = "hy4.dfly.hidden_correction.hidden_norm.weight"
    hy4_dfly_corr_embed_norm = "hy4.dfly.hidden_correction.embed_norm.weight"
    hy4_dfly_conf_w = "hy4.dfly.confidence_head.proj.weight"
    hy4_dfly_conf_b = "hy4.dfly.confidence_head.proj.bias"
    hy4_dfly_q_a_s = "hy4.dfly.self_attention.q_a_scale"
    hy4_dfly_kv_a_s = "hy4.dfly.self_attention.kv_a_scale"
    hy4_dfly_dense_s1 = "hy4.dfly.mlp.gate_scale"
    hy4_dfly_dense_s2 = "hy4.dfly.mlp.down_scale"
    hy4_dfly_dense_s3 = "hy4.dfly.mlp.up_scale"
    hy4_dense_w1 = "hy4.ffn.layer0.gate_weight"
    hy4_dense_w2 = "hy4.ffn.layer0.down_weight"
    hy4_dense_w3 = "hy4.ffn.layer0.up_weight"
    hy4_q_a_s = "hy4.self_attention.q_a_fp8_scale"
    hy4_kv_a_s = "hy4.self_attention.kv_a_fp8_scale"
    hy4_q_b_w = "hy4.self_attention.query_b_fp8_weight"
    hy4_q_b_s = "hy4.self_attention.query_b_fp8_scale"
    hy4_gate_w = "hy4.self_attention.gate_fp8_weight"
    hy4_gate_s = "hy4.self_attention.gate_fp8_scale"
    hy4_o_w = "hy4.self_attention.attention_output_fp8_weight"
    hy4_o_s = "hy4.self_attention.attention_output_fp8_scale"
    hy4_dense_s1 = "hy4.ffn.layer0.gate_scale"
    hy4_dense_s2 = "hy4.ffn.layer0.down_scale"
    hy4_dense_s3 = "hy4.ffn.layer0.up_scale"
    hy4_routed_expert_down_s = "hy4.moe.routed_expert_down_scale"
    hy4_routed_expert_up_s = "hy4.moe.routed_expert_up_scale"
    hy4_shared_s1 = "hy4.moe.shared_w1_scale"
    hy4_shared_s2 = "hy4.moe.shared_w2_scale"
    hy4_shared_s3 = "hy4.moe.shared_w3_scale"
    hy4_moe_gate_up_w = "hy4.moe.experts_gate_up_weight"
    hy4_moe_gate_up_s = "hy4.moe.experts_gate_up_scale"
    hy4_moe_gate_up_s2 = "hy4.moe.experts_gate_up_scale_2"
    hy4_moe_gate_up_i_s = "hy4.moe.experts_gate_up_input_scale"
    hy4_moe_down_w = "hy4.moe.experts_down_weight"
    hy4_moe_down_s = "hy4.moe.experts_down_scale"
    hy4_moe_down_s2 = "hy4.moe.experts_down_scale_2"
    hy4_moe_down_i_s = "hy4.moe.experts_down_input_scale"


W.gpt_style_tp_strategy.update(
    {
        Hy4W.hy4_attn_sink: sp_0,
        Hy4W.hy4_post_proj_norm: sp_id,
        Hy4W.hy4_q_a_w: sp_id,
        Hy4W.hy4_kv_a_w: sp_id,
        Hy4W.hy4_indexer_wq: sp_id,
        Hy4W.hy4_indexer_head_w: sp_id,
        Hy4W.hy4_indexer_wk: sp_id,
        Hy4W.hy4_indexer_token_norm: sp_id,
        Hy4W.hy4_indexer_kv_proj: sp_id,
        Hy4W.hy4_indexer_kgate: sp_id,
        Hy4W.hy4_indexer_key_norm: sp_id,
        Hy4W.hy4_indexer_key_norm_b: sp_id,
        Hy4W.hy4_indexer_ape: sp_id,
        Hy4W.hy4_hc_attn_fn: sp_id,
        Hy4W.hy4_hc_attn_base: sp_id,
        Hy4W.hy4_hc_attn_scale: sp_id,
        Hy4W.hy4_hc_ffn_fn: sp_id,
        Hy4W.hy4_hc_ffn_base: sp_id,
        Hy4W.hy4_hc_ffn_scale: sp_id,
        Hy4W.hy4_hc_head_fn: sp_id,
        Hy4W.hy4_hc_head_base: sp_id,
        Hy4W.hy4_hc_head_scale: sp_id,
        Hy4W.hy4_routed_expert_down_w: sp_id,
        Hy4W.hy4_routed_expert_up_w: sp_id,
        Hy4W.hy4_shared_w1: sp_id,
        Hy4W.hy4_shared_w2: sp_id,
        Hy4W.hy4_shared_w3: sp_id,
        Hy4W.hy4_moe_norm: sp_id,
        Hy4W.hy4_post_fc2_norm: sp_id,
        Hy4W.hy4_kv_kc: sp_0,
        Hy4W.hy4_kv_vc: sp_0,
        Hy4W.hy4_dfly_fusion_eh_proj: sp_id,
        Hy4W.hy4_dfly_fusion_enorm: sp_id,
        Hy4W.hy4_dfly_fusion_hnorm: sp_id,
        Hy4W.hy4_dfly_fusion_gate: sp_id,
        Hy4W.hy4_dfly_corr_gate: sp_id,
        Hy4W.hy4_dfly_corr_gate_s: sp_id,
        Hy4W.hy4_dfly_corr_up: sp_id,
        Hy4W.hy4_dfly_corr_up_s: sp_id,
        Hy4W.hy4_dfly_corr_down: sp_id,
        Hy4W.hy4_dfly_corr_down_s: sp_id,
        Hy4W.hy4_dfly_corr_hidden_norm: sp_id,
        Hy4W.hy4_dfly_corr_embed_norm: sp_id,
        Hy4W.hy4_dfly_conf_w: sp_id,
        Hy4W.hy4_dfly_conf_b: sp_id,
        Hy4W.hy4_dfly_q_a_s: sp_id,
        Hy4W.hy4_dfly_kv_a_s: sp_id,
        Hy4W.hy4_dfly_dense_s1: sp_id,
        Hy4W.hy4_dfly_dense_s2: sp_id,
        Hy4W.hy4_dfly_dense_s3: sp_id,
        Hy4W.hy4_dense_w1: sp_id,
        Hy4W.hy4_dense_w2: sp_id,
        Hy4W.hy4_dense_w3: sp_id,
        Hy4W.hy4_q_a_s: sp_id,
        Hy4W.hy4_kv_a_s: sp_id,
        Hy4W.hy4_q_b_w: sp_0,
        Hy4W.hy4_q_b_s: sp_0,
        Hy4W.hy4_gate_w: sp_0,
        Hy4W.hy4_gate_s: sp_0,
        Hy4W.hy4_o_w: sp_neg1,
        Hy4W.hy4_o_s: sp_neg1,
        Hy4W.hy4_dense_s1: sp_id,
        Hy4W.hy4_dense_s2: sp_id,
        Hy4W.hy4_dense_s3: sp_id,
        Hy4W.hy4_routed_expert_down_s: sp_id,
        Hy4W.hy4_routed_expert_up_s: sp_id,
        Hy4W.hy4_shared_s1: sp_id,
        Hy4W.hy4_shared_s2: sp_id,
        Hy4W.hy4_shared_s3: sp_id,
        Hy4W.hy4_moe_gate_up_w: sp_id,
        Hy4W.hy4_moe_gate_up_s: sp_id,
        Hy4W.hy4_moe_gate_up_s2: sp_id,
        Hy4W.hy4_moe_gate_up_i_s: sp_id,
        Hy4W.hy4_moe_down_w: sp_id,
        Hy4W.hy4_moe_down_s: sp_id,
        Hy4W.hy4_moe_down_s2: sp_id,
        Hy4W.hy4_moe_down_i_s: sp_id,
    }
)

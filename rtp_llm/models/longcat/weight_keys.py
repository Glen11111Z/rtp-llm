"""LongCat-2.5 lane-1 / Over-Embedding model-private weight keys and TP strategies."""

from rtp_llm.utils.model_weight import (
    W,
    ffn_sp_0,
    ffn_sp_neg1,
    ffn_sp_neg1_w13,
    sp_0,
    sp_id,
    sp_neg1,
)


class LongCatW:
    """Model-private weight keys for LongCatW."""

    lc_pre_ln1_gamma = "lc.pre_layernorm_1.gamma"
    lc_post_ln1_gamma = "lc.post_layernorm_1.gamma"
    lc_attn1_o_w = "lc.attn1.o_proj.weight"
    lc_attn1_o_s = "lc.attn1.o_proj.scale"
    lc_attn1_fusedqkrope_w = "lc.attn1.fusedqkrope.weight"
    lc_attn1_fusedqkrope_s = "lc.attn1.fusedqkrope.scale"
    lc_attn1_q_a_ln_gamma = "lc.attn1.q_a_layernorm.weight"
    lc_attn1_q_b_w = "lc.attn1.q_b_proj.weight"
    lc_attn1_q_b_s = "lc.attn1.q_b_proj.scale"
    lc_attn1_kv_a_ln_gamma = "lc.attn1.kv_a_layernorm.weight"
    lc_attn1_kv_b_w = "lc.attn1.kv_b_proj.weight"
    lc_attn1_kv_b_s = "lc.attn1.kv_b_proj.scale"
    lc_attn1_kc = "lc.attn1.kc.weight"
    lc_attn1_kc_s = "lc.attn1.kc.scale"
    lc_attn1_vc = "lc.attn1.vc.weight"
    lc_attn1_vc_s = "lc.attn1.vc.scale"
    lc_ffn1_w1 = "lc.ffn1.w1.weight"
    lc_ffn1_s1 = "lc.ffn1.w1.scale"
    lc_ffn1_w2 = "lc.ffn1.w2.weight"
    lc_ffn1_s2 = "lc.ffn1.w2.scale"
    lc_ffn1_w3 = "lc.ffn1.w3.weight"
    lc_ffn1_s3 = "lc.ffn1.w3.scale"
    lc_ffn1_w13 = "lc.ffn1.w13.weight"
    lc_ffn1_s13 = "lc.ffn1.w13.scale"
    lc_oe_embed_merged = "lc.oe_embed_merged.weight"
    lc_oe_proj_stacked = "lc.oe_proj_stacked.weight"


W.gpt_style_tp_strategy.update(
    {
        LongCatW.lc_pre_ln1_gamma: sp_id,
        LongCatW.lc_post_ln1_gamma: sp_id,
        LongCatW.lc_attn1_o_w: sp_0,
        LongCatW.lc_attn1_o_s: sp_0,
        LongCatW.lc_attn1_fusedqkrope_w: sp_id,
        LongCatW.lc_attn1_fusedqkrope_s: sp_id,
        LongCatW.lc_attn1_q_a_ln_gamma: sp_id,
        LongCatW.lc_attn1_q_b_w: sp_neg1,
        LongCatW.lc_attn1_q_b_s: sp_neg1,
        LongCatW.lc_attn1_kv_a_ln_gamma: sp_id,
        LongCatW.lc_attn1_kv_b_w: sp_neg1,
        LongCatW.lc_attn1_kv_b_s: sp_neg1,
        LongCatW.lc_attn1_kc: sp_0,
        LongCatW.lc_attn1_kc_s: sp_0,
        LongCatW.lc_attn1_vc: sp_0,
        LongCatW.lc_attn1_vc_s: sp_0,
        LongCatW.lc_ffn1_w1: ffn_sp_neg1,
        LongCatW.lc_ffn1_s1: ffn_sp_neg1,
        LongCatW.lc_ffn1_w2: ffn_sp_0,
        LongCatW.lc_ffn1_s2: ffn_sp_0,
        LongCatW.lc_ffn1_w3: ffn_sp_neg1,
        LongCatW.lc_ffn1_s3: ffn_sp_neg1,
        LongCatW.lc_ffn1_w13: ffn_sp_neg1_w13,
        LongCatW.lc_ffn1_s13: ffn_sp_neg1_w13,
        LongCatW.lc_oe_embed_merged: sp_id,
        LongCatW.lc_oe_proj_stacked: sp_id,
    }
)

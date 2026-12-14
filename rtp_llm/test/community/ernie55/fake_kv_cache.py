"""Fake framework ``KVCache`` + request plumbing for ERNIE-5.5 paged tests."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs, PyModelInputs

H_TAGS, D_TAGS = ("hca_kv", "hca_state", "swa_kv"), ("d_kv", "ernie_indexer_kv")
FULL_RATIO = {"hca_kv": 128, "d_kv": 1, "ernie_indexer_kv": 1}
TPB, GEN_NUM_PER_CYCLE, STRIDE_PAD = 256, 1, 96
ACTIVE_TAIL_BLOCKS = {"swa_kv": 2, "hca_state": 1}
_I32 = torch.int32


class FakeKVCache:
    def __init__(
        self,
        layer_tags,
        kv_itemsize,
        num_blocks,
        device,
        args,
        d_kv_entry_bytes=None,
        *,
        stride_pad=STRIDE_PAD,
        gen_num_per_cycle=GEN_NUM_PER_CYCLE,
        h_kv_entry_bytes=None,
        indexer_kv_entry_bytes=None,
    ):
        lt = self._layer_tags = [tuple(t) for t in layer_tags]
        p = self._stride_pad = int(stride_pad)
        g = self._gen = int(gen_num_per_cycle)
        a, k, r, u8 = args, kv_itemsize, FULL_RATIO, torch.uint8
        h_b, d_b, i_b = h_kv_entry_bytes, d_kv_entry_bytes, indexer_kv_entry_bytes
        hb = a.h_head_dim * k if h_b is None else h_b
        db = (a.d_kv_lora_rank + a.d_qk_rope_head_dim) * k if d_b is None else d_b
        ib = a.index_head_dim + 4 if i_b is None else i_b
        eb = self.entry_bytes = {"hca_kv": hb, "swa_kv": hb, "d_kv": db}
        eb.update({"hca_state": 8 * a.h_head_dim, "ernie_indexer_kv": ib})
        b = self.eb = {t: TPB // r[t] if t in r else (129 + g) & ~1 for t in eb}
        mk = lambda n: torch.full((num_blocks, n), 0xFF, dtype=u8, device=device)
        en = enumerate
        self.pools = {(i, t): mk(b[t] * eb[t] + p) for i, ts in en(lt) for t in ts}
        self.group_tags = gt = sorted({t for ts in lt for t in ts})
        self.layer_count = len(lt)
        self._free = {t: list(range(num_blocks - 1, 0, -1)) for t in gt}

    def clone_deep(self):
        o = FakeKVCache.__new__(FakeKVCache)
        o.__dict__.update(self.__dict__)
        o._layer_tags, o.group_tags = list(self._layer_tags), list(self.group_tags)
        o.entry_bytes, o.eb = dict(self.entry_bytes), dict(self.eb)
        o.pools = {k: v.clone() for k, v in self.pools.items()}
        o._free = {k: list(v) for k, v in self._free.items()}
        return o

    def get_layer_cache(self, layer, tag):
        if (layer, tag) not in self.pools:
            raise RuntimeError(f"layer={layer} does not own tag={tag}")
        return LayerKVCache(self.pools[(layer, tag)], TPB, layer, tag)

    def get_layer_cache_groups(self, layer):
        return [self.get_layer_cache(layer, t) for t in self._layer_tags[layer]]

    def get_seq_size_per_block(self, tag):
        return TPB

    get_kernel_seq_size_per_block = get_seq_size_per_block

    def get_entries_per_block(self, tag):
        return self.eb[tag]

    def alloc(self, tag):
        blk = self._free[tag].pop()
        for (_lid, t), pool in self.pools.items():
            if t == tag:
                pool[blk].fill_(0xFF)
        return blk


class FakeRequest:
    def __init__(self, cache):
        self.cache, self.tables = cache, {t: [] for t in cache.group_tags}

    def ensure(self, n_tokens):
        need = (n_tokens + TPB - 1) // TPB
        for tag, row in self.tables.items():
            while len(row) < need:
                row.append(self.cache.alloc(tag))
            if tag in ACTIVE_TAIL_BLOCKS:
                for k in range(max(0, need - ACTIVE_TAIL_BLOCKS[tag])):
                    row[k] = 0

    def share_prefix_from(self, other, n_blocks, fresh_tags=("hca_state",)):
        for tag in self.tables:
            if tag not in fresh_tags:
                self.tables[tag] = list(other.tables[tag][:n_blocks])


def _inputs(reqs, input_ids, input_lengths, prefix_lengths, is_prefill, device):
    B, tags = len(reqs), reqs[0].cache.group_tags
    max_b = max(max(len(r.tables[t]) for r in reqs for t in tags), 1)
    t32 = lambda v: torch.tensor(v, dtype=_I32)
    il, pl, e = t32(input_lengths), t32(prefix_lengths), torch.zeros(0, dtype=_I32)
    cu, by_tag = F.pad(torch.cumsum(il, 0), (1, 0)).to(_I32), {}
    for tag in tags:
        tbl = torch.zeros(B, max_b, dtype=_I32)
        for b, r in enumerate(reqs):
            if r.tables[tag]:
                tbl[b, : len(r.tables[tag])] = t32(r.tables[tag])
        a = PyAttentionInputs()
        a.is_prefill, a.input_lengths, a.cu_seqlens = is_prefill, il, cu
        p, s = (pl, e) if is_prefill else (e, pl.clone())
        a.prefix_lengths, a.sequence_lengths = p, s
        a.kv_cache_kernel_block_id_device = tbl.to(device)
        by_tag[tag] = a
    return PyModelInputs(input_ids=input_ids, attention_inputs=by_tag)


def _engine_forward(model, cache, inputs):
    from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model

    kw = dict(kv_cache=cache, transformer=model, args=model.args, _cp_enabled=False)
    kw.update(_capture_mtp_target_hidden=False, _last_cp_prefill_ctx=None)
    kw.update(_mtp_target_hidden_states=None, _build_prepare_streams_fn=lambda _: None)
    return Ernie55Model.forward(SimpleNamespace(**kw), inputs).hidden_states


def prefill(model, cache, reqs, chunks, device):
    for r, (c, p) in zip(reqs, chunks):
        r.ensure(p + c.numel())
    ls, ps = [int(c.numel()) for c, _ in chunks], [int(p) for _, p in chunks]
    inp = _inputs(reqs, torch.cat([c for c, _ in chunks]), ls, ps, True, device)
    return _engine_forward(model, cache, inp)


def decode(model, cache, reqs, tokens, positions, device):
    for r, p in zip(reqs, positions):
        r.ensure(p + 1)
    inp = _inputs(reqs, tokens, [1] * len(reqs), list(positions), False, device)
    return _engine_forward(model, cache, inp)


def _apply_multimax_if_set(model, logits):
    if model.multimax_ranges is not None and model.multimax_ts is not None:
        from rtp_llm.models_py.modules.ernie55.quant import multimax

        return multimax(logits, model.multimax_ranges, model.multimax_ts)
    return logits


def _logits(model, h):
    return _apply_multimax_if_set(model, F.linear(h, model.lm_head).float())


def _make_cache(model, device, num_blocks=48):
    tags = [H_TAGS if layer.is_h else D_TAGS for layer in model.layers]
    return FakeKVCache(tags, model.embed.element_size(), num_blocks, device, model.args)


def engine_logits(model, h):
    if "_engine_lm_head_f32" not in model.__dict__:
        model._engine_lm_head_f32 = model.lm_head.float()
    w = model._engine_lm_head_f32
    return _apply_multimax_if_set(model, torch.mm(h.float(), w.t()))


make_cache = _make_cache

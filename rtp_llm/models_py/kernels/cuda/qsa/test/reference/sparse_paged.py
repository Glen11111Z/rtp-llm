import torch


def _reference(q, cache, block_table, kv_lens, selected):
    batch, q_heads, query_len, head_dim = q.shape
    page_size = cache.shape[3]
    kv_heads = cache.shape[2]
    group_size = q_heads // kv_heads
    scale = head_dim**-0.5
    out = torch.zeros_like(q)
    for b in range(batch):
        for s in range(query_len):
            indices = selected[b, s]
            indices = indices[(indices >= 0) & (indices < kv_lens[b, s])]
            if not indices.numel():
                continue
            pages = block_table[b, (indices // page_size).long()].long()
            offsets = (indices % page_size).long()
            for kv_head in range(kv_heads):
                h_start = kv_head * group_size
                h_end = h_start + group_size
                keys = cache[pages, 0, kv_head, offsets].float()
                values = cache[pages, 1, kv_head, offsets].float()
                score = (q[b, h_start:h_end, s].float() @ keys.T) * scale
                out[b, h_start:h_end, s] = (score.softmax(dim=-1) @ values).to(
                    out.dtype
                )
    return out

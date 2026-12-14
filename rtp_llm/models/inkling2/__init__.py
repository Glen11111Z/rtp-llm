"""Inkling-2 & Inkling-2-Loop model package.

``desc.py`` holds registration and config parsing, ``weight.py`` the exact-dtype
checkpoint descriptors, ``kv_cache.py`` the 48-logical-layer KV + sconv schedule.
"""

from rtp_llm.frontend.tokenizer_factory.tokenizers.inkling2_tokenizer import (  # noqa: F401
    Inkling2Tokenizer,
)
from rtp_llm.models.inkling2.desc import (  # noqa: F401
    Inkling2,
    Inkling2Loop,
    get_inkling2_config,
    get_inkling2_logical_schedule,
)
from rtp_llm.models.inkling2.kv_cache import (  # noqa: F401
    FULL_KV_TAG,
    INKLING2_CACHE_KEY_HASH_SEED,
    SCONV_STATE_TAG,
    SWA_KV_TAG,
    Inkling2LayerStep,
    build_inkling2_kv_cache_spec_descs,
    build_inkling2_logical_schedule,
    build_inkling2_mtp_kv_cache_spec_descs,
    compute_swa_active_tail_blocks,
    configure_inkling2_kv_cache,
    configure_inkling2_mtp_kv_cache,
    resolve_local_kv_heads,
    sconv_state_entry_elems,
)
from rtp_llm.models.inkling2.mtp import (  # noqa: F401
    INKLING2_MTP_W,
    Inkling2LoopMtp,
    Inkling2Mtp,
    Inkling2MtpWeightInfo,
    get_inkling2_mtp_config,
)
from rtp_llm.models.inkling2.weight import (  # noqa: F401
    INKLING2_W,
    Inkling2AtomicWeight,
    Inkling2ExpertAtomicWeight,
    Inkling2WeightInfo,
    merge_inkling2_loop_message_queries,
    sp_ep_0,
    sp_kv_0,
    sp_kv_1,
)

import itertools
from unittest import SkipTest, TestCase, main

import torch
from torch import dtype as _dtype

from rtp_llm.models_py.modules.hybrid.dense_mlp import DenseMLP
from rtp_llm.models_py.modules.hybrid.test.dense_mlp_ref import DenseMLP as DenseMLPRef
from rtp_llm.ops import ActivationType, ParallelismConfig
from rtp_llm.utils.model_weight import W


class MLPTest(TestCase):
    DTYPES = [torch.half, torch.bfloat16]
    NUM_TOKENS = [7, 83, 4096]
    # Keep (83, 8192, bfloat16) which exercises the H20-specific accumulation path.
    HIDDEN_SIZES = [768, 2048, 8192]

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        torch.set_default_device("cuda")

    def tearDown(self) -> None:
        torch.set_default_device("cpu")

    def _run_mlp_test_for_shape(self, hidden_size: int, dtype: _dtype):
        torch.manual_seed(0)
        parallelism_config = ParallelismConfig()
        parallelism_config.tp_size = 1
        parallelism_config.tp_rank = 0

        weights = {}
        weights[W.ffn_w1] = torch.empty(hidden_size, 4 * hidden_size, dtype=dtype)
        torch.nn.init.xavier_uniform_(weights[W.ffn_w1])
        weights[W.ffn_w3] = torch.empty(hidden_size, 4 * hidden_size, dtype=dtype)
        torch.nn.init.xavier_uniform_(weights[W.ffn_w3])
        weights[W.ffn_w2] = torch.empty(4 * hidden_size, hidden_size, dtype=dtype)
        torch.nn.init.xavier_uniform_(weights[W.ffn_w2])

        qwen3_mlp = DenseMLPRef(
            weights[W.ffn_w1],
            weights[W.ffn_w3],
            weights[W.ffn_w2],
            ActivationType.Swiglu,
        )
        qwen3_mlp_fused = DenseMLP(
            ActivationType.Swiglu, parallelism_config, weights, quant_config=None
        )

        for num_tokens in self.NUM_TOKENS:
            with self.subTest(
                num_tokens=num_tokens, hidden_size=hidden_size, dtype=dtype
            ):
                x = torch.randn(num_tokens, hidden_size, dtype=dtype)
                self.assertTrue(
                    torch.allclose(
                        qwen3_mlp(x), qwen3_mlp_fused(x), atol=1e-2, rtol=1e-2
                    )
                )

    def test_mlp(self):
        for hidden_size, dtype in itertools.product(self.HIDDEN_SIZES, self.DTYPES):
            self._run_mlp_test_for_shape(hidden_size, dtype)


if __name__ == "__main__":
    main()

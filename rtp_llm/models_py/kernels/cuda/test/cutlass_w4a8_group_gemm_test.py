# !/usr/bin/python3
# coding=utf-8

import itertools
from unittest import SkipTest, TestCase, main

import torch
from rtp_kernel.w4a8_group_gemm import (
    block_compare_relative,
    compute_reorder_stride,
    dequantize_int4b_to_fp8,
    initialize_tensor,
    pack_scale_fp8,
    reorder_tensor,
    unified_encode_int4b,
    w4a8_group_gemm_ptpc,
)


def torch_ref(
    a: torch.Tensor, b: torch.Tensor, a_scales: torch.Tensor, output_dtype: torch.dtype
) -> torch.Tensor:
    output = torch.matmul(a.to(output_dtype), b.to(output_dtype))
    output = output * a_scales.to(output_dtype)
    return output


class W4a8GroupGemmOpTest(TestCase):
    NUM_EXPERT = [5, 128]
    M = [1, 8, 16, 32, 64, 128, 1024]
    GROUP_SIZE = [128]
    OUTPUT_TYPE = [torch.bfloat16]

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        torch.set_default_device("cuda")
        self.device = "cuda"

    def tearDown(self) -> None:
        torch.set_default_device("cpu")

    def _prepare_expert_weights(self, num_expert: int, n: int, k: int, group_size: int):
        b = torch.empty((num_expert, n, k // 2), dtype=torch.int8, device=self.device)
        initialize_tensor(b)
        b_unified = reorder_tensor(unified_encode_int4b(b))

        b_scales = torch.empty(
            (num_expert, k // group_size, n),
            dtype=torch.float8_e4m3fn,
            device=self.device,
        )
        initialize_tensor(b_scales, -0.1, 0.1)
        b_packed_scales = pack_scale_fp8(b_scales)

        b_zero = torch.empty(
            (num_expert, k // group_size, n),
            dtype=torch.float8_e4m3fn,
            device=self.device,
        )
        initialize_tensor(b_zero, 0.0, 0.0)

        b_strides = compute_reorder_stride(num_expert, n, k)
        b_scales_strides = (
            torch.tensor([n, 0], dtype=torch.int64, device=self.device)
            .unsqueeze(0)
            .repeat(num_expert, 1, 1)
        )
        # Pre-dequantize per-expert B^T once across all M values for this num_expert.
        b_fp8_t_list = [
            dequantize_int4b_to_fp8(
                b[e].squeeze(0),
                b_scales[e].squeeze(0),
                b_zero[e].squeeze(0),
                group_size,
            ).T.contiguous()
            for e in range(num_expert)
        ]
        return b_unified, b_packed_scales, b_strides, b_scales_strides, b_fp8_t_list

    def _run_w4a8_group_gemm_op_test(
        self,
        num_expert: int,
        m: int,
        group_size: int,
        output_dtype: torch.dtype,
        prepared_weights=None,
    ):
        n = 4096
        k = 2048
        assert k % group_size == 0

        if prepared_weights is None:
            prepared_weights = self._prepare_expert_weights(
                num_expert, n, k, group_size
            )
        b_unified, b_packed_scales, b_strides, b_scales_strides, b_fp8_t_list = (
            prepared_weights
        )

        expert_offsets = (
            torch.arange(num_expert + 1, dtype=torch.int32, device=self.device) * m
        )
        problem_sizes = (
            torch.tensor([n, m, k], dtype=torch.int32, device=self.device)
            .unsqueeze(0)
            .expand(num_expert, 3)
            .contiguous()
        )

        a = torch.empty(
            (num_expert * m, k), dtype=torch.float8_e4m3fn, device=self.device
        )
        initialize_tensor(a, -0.1, 0.1)

        a_out_scales = torch.ones(
            (num_expert * m, 1), dtype=torch.float32, device=self.device
        )

        a_strides = torch.full((num_expert,), k, dtype=torch.int64, device=self.device)
        c_strides = torch.full((num_expert,), n, dtype=torch.int64, device=self.device)

        output = torch.zeros(
            (num_expert * m, n), dtype=output_dtype, device=self.device
        )

        ref = torch.zeros((num_expert * m, n), dtype=output_dtype, device=self.device)

        for e in range(num_expert):
            a_e = a[e * m : (e + 1) * m]
            a_out_scales_e = a_out_scales[e * m : (e + 1) * m]
            ref[e * m : (e + 1) * m] = torch_ref(
                a_e, b_fp8_t_list[e], a_out_scales_e, output_dtype
            )

        w4a8_group_gemm_ptpc(
            output,
            a,
            b_unified,
            b_packed_scales,
            a_out_scales,
            expert_offsets[:-1],
            problem_sizes,
            a_strides,
            b_strides,
            b_scales_strides,
            c_strides,
            group_size,
        )

        for e in range(num_expert):
            o = output[e * m : (e + 1) * m]
            r = ref[e * m : (e + 1) * m]
            if not block_compare_relative(o, r):
                torch.testing.assert_close(o, r, rtol=5e-2, atol=1e-2)

    def test_w4a8_group_gemm(self):
        for num_expert, group_size, output_dtype in itertools.product(
            self.NUM_EXPERT, self.GROUP_SIZE, self.OUTPUT_TYPE
        ):
            prepared_weights = self._prepare_expert_weights(
                num_expert, 4096, 2048, group_size
            )
            for m in self.M:
                with self.subTest(
                    num_expert=num_expert,
                    m=m,
                    group_size=group_size,
                    output_dtype=output_dtype,
                ):
                    self._run_w4a8_group_gemm_op_test(
                        num_expert, m, group_size, output_dtype, prepared_weights
                    )

    def _run_pack_scale_fp8_gpu_test(self, m: int, n: int):
        input = torch.rand((m, n), device=self.device).to(torch.float8_e4m3fn)
        output = pack_scale_fp8(input)  # cuda version
        output_ref = pack_scale_fp8(input.cpu()).to(self.device)  # cpu version
        torch.testing.assert_close(output, output_ref)

    def test_pack_scale_fp8_gpu(self):
        for m, n in ((1024, 1024), (1024, 2048), (2048, 1024), (2048, 4096)):
            with self.subTest(m=m, n=n):
                self._run_pack_scale_fp8_gpu_test(m, n)

    def _run_unified_encode_int4b_gpu_test(self, m: int, n: int):
        input = torch.rand((m, n), device=self.device).to(torch.int8)
        output = unified_encode_int4b(input)  # cuda version
        output_ref = unified_encode_int4b(input.cpu()).to(self.device)  # cpu version
        torch.testing.assert_close(output, output_ref)

    def test_unified_encode_int4b_gpu(self):
        for m, n in ((1024, 1024), (1024, 2048), (2048, 1024), (2048, 4096)):
            with self.subTest(m=m, n=n):
                self._run_unified_encode_int4b_gpu_test(m, n)

    def _run_reorder_tensor_3d_gpu_test(self, num_expert: int, n: int, k: int):
        input = torch.rand((num_expert, n, k // 2), device=self.device).to(torch.int8)
        output = reorder_tensor(input)  # cuda version
        output_ref = reorder_tensor(input.cpu()).to(self.device)  # cpu version
        torch.testing.assert_close(output, output_ref)

    def test_reorder_tensor_3d_gpu(self):
        for params in itertools.product(
            [1, 5],
            [1024, 4096],
            [1024, 2048],
        ):
            with self.subTest(num_expert=params[0], n=params[1], k=params[2]):
                self._run_reorder_tensor_3d_gpu_test(*params)

    def _run_reorder_tensor_2d_gpu_test(self, n: int, k: int):
        input = torch.rand((n, k // 2), device=self.device).to(torch.int8)
        output = reorder_tensor(input)  # cuda version, 2D
        output_ref = reorder_tensor(input.cpu()).to(self.device)  # cpu version, 2D
        torch.testing.assert_close(output, output_ref)

        # 2D result must match the corresponding slice of the 3D path.
        output_3d = reorder_tensor(input.unsqueeze(0)).squeeze(0)
        torch.testing.assert_close(output, output_3d)

    def test_reorder_tensor_2d_gpu(self):
        for params in itertools.product(
            [1024, 4096],
            [1024, 2048],
        ):
            with self.subTest(n=params[0], k=params[1]):
                self._run_reorder_tensor_2d_gpu_test(*params)


if __name__ == "__main__":
    main()

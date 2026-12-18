#include "rtp_llm/models_py/bindings/RegisterOps.h"
#include "rtp_llm/models_py/bindings/ppu/PpuSiluMulMxfp4Op.h"
#include "rtp_llm/models_py/bindings/cuda/RegisterBaseBindings.hpp"
#include "rtp_llm/models_py/bindings/cuda/RegisterAttnOpBindings.hpp"
#include "rtp_llm/models_py/bindings/ppu/FusedRopeKVCacheOp.h"
#include "rtp_llm/models_py/bindings/ppu/AcblasLtInt8GemmOp.h"
#ifdef USE_PPU
#include "rtp_llm/models_py/bindings/common/Torch_ext.h"
#include "rtp_llm/models_py/bindings/ppu/kernels/qwen3_qk_norm_rope.h"
#include <climits>
#endif
#ifdef ENABLE_FP8
#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp8_quant.h"
#endif
#include "rtp_llm/models_py/bindings/common/kernels/moe/ep_utils.h"

namespace rtp_llm {

#ifndef ENABLE_FP8
// PPU stubs for FP8 quant functions (needed by fp8_kernel.py import chain)
static void
per_tensor_quant_fp8_stub(torch::Tensor input, torch::Tensor output_q, torch::Tensor output_s, bool is_static) {
    throw std::runtime_error("per_tensor_quant_fp8 not available on PPU (ENABLE_FP8 not defined)");
}
static void per_token_quant_fp8_stub(torch::Tensor input, torch::Tensor output_q, torch::Tensor output_s) {
    throw std::runtime_error("per_token_quant_fp8 not available on PPU (ENABLE_FP8 not defined)");
}
#endif

#ifdef USE_PPU
// False means no mutation. Never retry the reference after launching in place.
static bool tryQwen3QkNormRope(const torch::Tensor& qkv,
                               const torch::Tensor& qw,
                               const torch::Tensor& kw,
                               const torch::Tensor& cache,
                               const torch::Tensor& positions,
                               float eps) {
    if (!qkv.is_cuda() || qkv.get_device() != at::cuda::current_device() ||
        qkv.dim() != 2 || qkv.size(1) != 4096 || qkv.size(0) < 1 || qkv.size(0) > INT_MAX)
        return false;
    const auto packed = [&](const torch::Tensor& t) {
        return t.device() == qkv.device() && t.is_contiguous() && t.scalar_type() == at::kBFloat16 &&
               reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
    };
    if (!packed(qkv) || !packed(qw) || !packed(kw) || qw.dim() != 1 || kw.dim() != 1 ||
        qw.numel() != 128 || kw.numel() != 128 || cache.device() != qkv.device() ||
        cache.scalar_type() != at::kFloat || !cache.is_contiguous() || cache.dim() != 2 ||
        cache.size(1) != 128 || cache.size(0) < 1 || cache.size(0) > INT_MAX ||
        positions.device() != qkv.device() || positions.scalar_type() != at::kInt ||
        !positions.is_contiguous() || positions.dim() != 1 || positions.numel() < qkv.size(0))
        return false;
    launchQwen3QkNormRope(qkv.data_ptr(), qw.data_ptr(), kw.data_ptr(), cache.data_ptr<float>(),
                         positions.data_ptr<int32_t>(), qkv.size(0), cache.size(0), eps, GET_CURRENT_STREAM());
    const auto status = cudaGetLastError();
    TORCH_CHECK(status == cudaSuccess, "Qwen3 QK norm RoPE launch failed: ", cudaGetErrorString(status));
    return true;
}

static bool tryQwen3QkNormRopeKV(const torch::Tensor& qkv,
                               const torch::Tensor& qw,
                               const torch::Tensor& kw,
                               const torch::Tensor& cache,
                               const torch::Tensor& positions,
                               float eps, const torch::Tensor& pages,
                               const torch::Tensor& batch, const torch::Tensor& indptr,
                               const torch::Tensor& indices) {
    if (!qkv.is_cuda() || qkv.get_device() != at::cuda::current_device() ||
        qkv.dim() != 2 || qkv.size(1) != 4096 || qkv.size(0) < 1 || qkv.size(0) > INT_MAX)
        return false;
    const auto packed = [&](const torch::Tensor& t) {
        return t.device() == qkv.device() && t.is_contiguous() && t.scalar_type() == at::kBFloat16 &&
               reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
    };
    if (!packed(qkv) || !packed(qw) || !packed(kw) || qw.dim() != 1 || kw.dim() != 1 ||
        qw.numel() != 128 || kw.numel() != 128 || cache.device() != qkv.device() ||
        cache.scalar_type() != at::kFloat || !cache.is_contiguous() || cache.dim() != 2 ||
        cache.size(1) != 128 || cache.size(0) < 1 || cache.size(0) > INT_MAX ||
        positions.device() != qkv.device() || positions.scalar_type() != at::kInt ||
        !positions.is_contiguous() || positions.dim() != 1 || positions.numel() < qkv.size(0))
        return false;
    auto vector = [&](const torch::Tensor& t) {
        return t.device() == qkv.device() && t.is_contiguous() && t.scalar_type() == at::kInt &&
               t.dim() == 1 && t.numel() > 0 && t.numel() <= INT_MAX;
    };
    if (!packed(pages) || pages.dim() != 5 || pages.size(0) <= 0 || pages.size(0) > INT_MAX ||
        pages.size(1) != 2 || pages.size(2) != 8 || pages.size(4) != 128 ||
        (pages.size(3) != 16 && pages.size(3) != 64) ||
        !vector(batch) || !vector(indptr) || !vector(indices) ||
        indptr.numel() < 2 || batch.numel() < qkv.size(0))
        return false;
    launchQwen3QkNormRopeKV(qkv.data_ptr(), qw.data_ptr(), kw.data_ptr(), cache.data_ptr<float>(),
                            positions.data_ptr<int32_t>(), qkv.size(0), cache.size(0), eps,
                            pages.data_ptr(), batch.data_ptr<int32_t>(), indptr.data_ptr<int32_t>(),
                            indices.data_ptr<int32_t>(), pages.size(3), pages.size(0),
                            indptr.numel()-1, indices.numel(), reinterpret_cast<cudaStream_t>(GET_CURRENT_STREAM()));
    const auto status = cudaGetLastError();
    TORCH_CHECK(status == cudaSuccess, "Qwen3 QK norm RoPE launch failed: ", cudaGetErrorString(status));
    return true;
}
#endif

void registerPyModuleOps(py::module& rtp_ops_m) {
#ifdef USE_PPU
    rtp_ops_m.def("try_qwen3_qk_norm_rope_kv_", &tryQwen3QkNormRopeKV);
    rtp_ops_m.def("try_qwen3_qk_norm_rope_", &tryQwen3QkNormRope);
    py::class_<rtp_llm::AcblasLtInt8Gemm>(rtp_ops_m, "AcblasLtInt8Gemm")
        .def(py::init<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t>(),
             py::arg("A"), py::arg("W"), py::arg("acc"), py::arg("workspace"), py::arg("pick") = 0)
        .def(py::init<torch::Tensor, torch::Tensor, int64_t>(),
             py::arg("W"), py::arg("workspace"), py::arg("pick") = 0)
        .def("run_fast",
             &rtp_llm::AcblasLtInt8Gemm::run_fast,
             py::arg("q"), py::arg("q_scale"), py::arg("w_scale"),
             py::arg("acc"), py::arg("out") = torch::Tensor(),
             py::arg("bias") = torch::Tensor(),
             py::arg("workspace") = torch::Tensor())
        .def("run",
             &rtp_llm::AcblasLtInt8Gemm::run,
             py::arg("act_scale"), py::arg("w_scale"), py::arg("out"),
             py::arg("rows"), py::arg("bias") = torch::Tensor())
        .def("run_gemm", &rtp_llm::AcblasLtInt8Gemm::run_gemm)
        .def("run_gemm_fast",
             &rtp_llm::AcblasLtInt8Gemm::run_gemm_fast,
             py::arg("q"), py::arg("acc"),
             py::arg("workspace") = torch::Tensor())
        .def("run_fast_alloc",
             &rtp_llm::AcblasLtInt8Gemm::run_fast_alloc,
             py::arg("q"), py::arg("q_scale"), py::arg("w_scale"),
             py::arg("bias") = torch::Tensor(),
             py::arg("workspace") = torch::Tensor())
        .def("forward_bf16",
             &rtp_llm::AcblasLtInt8Gemm::forward_bf16,
             py::arg("x"), py::arg("w_scale"),
             py::arg("bias") = torch::Tensor(),
             py::arg("workspace") = torch::Tensor())
        .def("forward_rmsnorm_bf16",
             &rtp_llm::AcblasLtInt8Gemm::forward_rmsnorm_bf16,
             py::arg("x"), py::arg("gamma"), py::arg("eps"),
             py::arg("w_scale"), py::arg("bias") = torch::Tensor(),
             py::arg("workspace") = torch::Tensor())
        .def("forward_rmsnorm_int32",
             &rtp_llm::AcblasLtInt8Gemm::forward_rmsnorm_int32,
             py::arg("x"), py::arg("gamma"), py::arg("eps"),
             py::arg("workspace") = torch::Tensor())
        .def("mlp_tail",
             &rtp_llm::AcblasLtInt8Gemm::mlp_tail,
             py::arg("acc"), py::arg("act_scale"), py::arg("up_w_scale"),
             py::arg("up_bias") = torch::Tensor(),
             py::arg("residual"), py::arg("down_w_scale"),
             py::arg("down_bias") = torch::Tensor(),
             py::arg("rows"), py::arg("workspace") = torch::Tensor())
        .def("mlp_block",
             &rtp_llm::AcblasLtInt8Gemm::mlp_block,
             py::arg("up"), py::arg("x"), py::arg("gamma"), py::arg("eps"),
             py::arg("up_w_scale"), py::arg("up_bias") = torch::Tensor(),
             py::arg("residual"), py::arg("down_w_scale"),
             py::arg("down_bias") = torch::Tensor(),
             py::arg("workspace") = torch::Tensor())
        .def("mlp_block_add",
             &rtp_llm::AcblasLtInt8Gemm::mlp_block_add,
             py::arg("up"), py::arg("residual"), py::arg("x"), py::arg("gamma"),
             py::arg("eps"), py::arg("up_w_scale"),
             py::arg("up_bias") = torch::Tensor(),
             py::arg("down_w_scale"), py::arg("down_bias") = torch::Tensor(),
             py::arg("workspace") = torch::Tensor())
        .def("mlp_block_from_attn",
             &rtp_llm::AcblasLtInt8Gemm::mlp_block_from_attn,
             py::arg("o"), py::arg("up"), py::arg("x"),
             py::arg("o_w_scale"), py::arg("o_bias") = torch::Tensor(),
             py::arg("residual"), py::arg("gamma"), py::arg("eps"),
             py::arg("up_w_scale"), py::arg("up_bias") = torch::Tensor(),
             py::arg("down_w_scale"), py::arg("down_bias") = torch::Tensor(),
             py::arg("workspace") = torch::Tensor())
        .def("mlp_block_from_attn_next", &rtp_llm::AcblasLtInt8Gemm::mlp_block_from_attn_next)
        .def("qwen3_chunked_qkv", &rtp_llm::AcblasLtInt8Gemm::qwen3_chunked_qkv)
        .def("qwen3_chunked_block", &rtp_llm::AcblasLtInt8Gemm::qwen3_chunked_block)
        .def("algo", &rtp_llm::AcblasLtInt8Gemm::algo)
        .def("workspace_required", &rtp_llm::AcblasLtInt8Gemm::workspace_required)
        .def("num_plans", &rtp_llm::AcblasLtInt8Gemm::num_plans);

    rtp_ops_m.def("ppu_silu_and_mul_post_quant_mxfp4",
                  [](torch::Tensor gate_up, py::object swiglu_limit) {
                      const bool apply_swiglu_limit = !swiglu_limit.is_none();
                      const double limit = apply_swiglu_limit ? swiglu_limit.cast<double>() : 0.0;
                      return rtp_llm::PpuSiluAndMulPostQuantMxfp4(
                          gate_up, limit, apply_swiglu_limit);
                  },
                  "PPU fused SwiGLU and compact MXFP4 quantization",
                  py::arg("gate_up"),
                  py::arg("swiglu_limit") = py::none());
#endif

#ifdef ENABLE_FP8
    rtp_ops_m.def("per_tensor_quant_fp8",
                  &per_tensor_quant_fp8,
                  py::arg("input"),
                  py::arg("output_q"),
                  py::arg("output_s"),
                  py::arg("is_static"));

    rtp_ops_m.def(
        "per_token_quant_fp8", &per_token_quant_fp8, py::arg("input"), py::arg("output_q"), py::arg("output_s"));
#else
    rtp_ops_m.def("per_tensor_quant_fp8",
                  &per_tensor_quant_fp8_stub,
                  py::arg("input"),
                  py::arg("output_q"),
                  py::arg("output_s"),
                  py::arg("is_static"));

    rtp_ops_m.def(
        "per_token_quant_fp8", &per_token_quant_fp8_stub, py::arg("input"), py::arg("output_q"), py::arg("output_s"));
#endif

    rtp_ops_m.def("moe_pre_reorder",
                  &moe_pre_reorder,
                  "moe ep permute kernel",
                  py::arg("input"),
                  py::arg("topk_ids"),
                  py::arg("token_expert_indices"),
                  py::arg("expert_map") = py::none(),
                  py::arg("n_expert"),
                  py::arg("n_local_expert"),
                  py::arg("topk"),
                  py::arg("align_block_size") = py::none(),
                  py::arg("permuted_input"),
                  py::arg("expert_first_token_offset"),
                  py::arg("inv_permuted_idx"),
                  py::arg("permuted_idx"));

    rtp_ops_m.def("moe_post_reorder",
                  &moe_post_reorder,
                  "moe ep unpermute kernel",
                  py::arg("permuted_hidden_states"),
                  py::arg("topk_weights"),
                  py::arg("inv_permuted_idx"),
                  py::arg("expert_first_token_offset") = py::none(),
                  py::arg("topk"),
                  py::arg("hidden_states"));

    registerBaseCudaBindings(rtp_ops_m);
    registerAttnOpBindings(rtp_ops_m);
    registerFusedRopeKVCacheOp(rtp_ops_m);
}

}  // namespace rtp_llm

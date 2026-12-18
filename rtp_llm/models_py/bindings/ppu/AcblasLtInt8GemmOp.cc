// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#include "rtp_llm/models_py/bindings/ppu/AcblasLtInt8GemmOp.h"

#include "rtp_llm/models_py/bindings/ppu/kernels/acblaslt_int8_fused.h"
#include "rtp_llm/models_py/bindings/ppu/kernels/acblaslt_int8_quant.h"

#ifdef USE_PPU
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "rtp_llm/models_py/bindings/common/Torch_ext.h"
#include "rtp_llm/models_py/bindings/ppu/acblaslt_runtime.h"

namespace rtp_llm {

namespace {
// Keep in sync with _pad_rows in int8_acblaslt_backend.py. Plans are cached
// per padded M; buckets coarsen with M because a new bucket costs 448 plan
// creations and, above ~1536 rows, ~40MB of vendor workspace per linear.
int64_t padRows(int64_t rows) {
  if (rows <= 64) {
    return (rows + 7) / 8 * 8;
  }
  if (rows <= 256) {
    return (rows + 15) / 16 * 16;
  }
  if (rows <= 1024) {
    return (rows + 63) / 64 * 64;
  }
  if (rows <= 1536) {
    return (rows + 127) / 128 * 128;
  }
  return (rows + 255) / 256 * 256;
}

bool traceEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("PPU_ACB_TRACE");
    return v != nullptr && v[0] != '0';
  }();
  return on;
}

// Bounded per-thread scratch shared by every layer. The cache is leaked on
// purpose: torch storages must not be released on a C++ thread without the GIL
// during process teardown. Views are made with from_blob so they own nothing
// and merely borrow the cached storage.
// Match the opt-in decoder limit in int8_acblaslt_backend.py. The allocation
// and capacity check must use the same immutable limit for the process.
int64_t scratchMaxRows() {
  static const int64_t limit = [] {
    const char* env = std::getenv("PPU_INT8_ACBLASLT_MAX_ROWS");
    const std::string value = env ? env : "";
    return value == "4096" ? 4096 : (value == "3072" ? 3072 : 2048);
  }();
  return limit;
}

constexpr int64_t kScratchMaxK       = 4096;
constexpr int64_t kScratchMaxN       = 6144;
constexpr size_t  kScratchMaxThreads = 2;

struct AcbScratchBuffers {
  torch::Tensor q;
  torch::Tensor q_scale;
  torch::Tensor acc;
  // pad-sized views keyed by (pad, k, n). Building them with view/narrow cost
  // ~9 dispatcher calls per op invocation; the same few shapes recur, so the
  // metadata is cached instead of rebuilt on every forward.
  std::unordered_map<uint64_t, std::array<torch::Tensor, 3>> views;
};

struct AcbScratchKey {
  int               device = 0;
  std::thread::id   thread;
  bool operator==(const AcbScratchKey& o) const {
    return device == o.device && thread == o.thread;
  }
};

struct AcbScratchKeyHash {
  size_t operator()(const AcbScratchKey& k) const {
    return std::hash<int>()(k.device) ^
           (std::hash<std::thread::id>()(k.thread) << 1);
  }
};

std::unordered_map<AcbScratchKey, AcbScratchBuffers*, AcbScratchKeyHash>&
scratch_cache() {
  static auto* cache =
      new std::unordered_map<AcbScratchKey, AcbScratchBuffers*, AcbScratchKeyHash>();
  return *cache;
}

std::mutex& scratch_mutex() {
  static auto* mu = new std::mutex();
  return *mu;
}

// Fills pad-sized from_blob views when the shape fits the caps. Returns false
// when the caller must fall back to per-call allocations.
bool acquire_scratch(int64_t                      pad,
                     int64_t                      k,
                     int64_t                      n,
                     const torch::TensorOptions&  options,
                     torch::Tensor*               q,
                     torch::Tensor*               q_scale,
                     torch::Tensor*               acc) {
  const int64_t max_rows = scratchMaxRows();
  if (pad <= 0 || pad > max_rows || k > kScratchMaxK || n > kScratchMaxN) {
    return false;
  }
  const int          device = options.device().has_index() ? options.device().index() : 0;
  AcbScratchKey      key{device, std::this_thread::get_id()};
  std::lock_guard<std::mutex> lock(scratch_mutex());
  auto&              cache = scratch_cache();
  auto               it    = cache.find(key);
  AcbScratchBuffers* buf   = nullptr;
  if (it != cache.end()) {
    buf = it->second;
  } else {
    if (cache.size() >= kScratchMaxThreads) {
      return false;
    }
    const auto dev_opt = options.device(options.device());
    buf                = new AcbScratchBuffers();
    buf->q             = torch::empty({max_rows, kScratchMaxK}, dev_opt.dtype(torch::kChar));
    buf->q_scale       = torch::empty({max_rows, 1}, dev_opt.dtype(torch::kFloat));
    buf->acc           = torch::empty({max_rows, kScratchMaxN}, dev_opt.dtype(torch::kInt));
    cache.emplace(key, buf);
  }
  // Views are built with metadata-only ops on the cached tensors. from_blob
  // asked the CUDA runtime about the pointer on every call (visible as ~500
  // cudaPointerGetAttributes per forward), and the flattened packed region is
  // exactly the contiguous [pad, k] / [pad, n] layout the GEMM expects.
  const uint64_t view_key = static_cast<uint64_t>(pad) |
                            (static_cast<uint64_t>(k) << 24) |
                            (static_cast<uint64_t>(n) << 48);
  auto vit = buf->views.find(view_key);
  if (vit == buf->views.end()) {
    std::array<torch::Tensor, 3> made{
        buf->q.view({-1}).narrow(0, 0, pad * k).view({pad, k}),
        buf->q_scale.view({-1}).narrow(0, 0, pad).view({pad, 1}),
        buf->acc.view({-1}).narrow(0, 0, pad * n).view({pad, n}),
    };
    vit = buf->views.emplace(view_key, std::move(made)).first;
  }
  *q       = vit->second[0];
  *q_scale = vit->second[1];
  *acc     = vit->second[2];
  return true;
}

void resolveWorkspace(const torch::Tensor& ws_in,
                      void* default_ptr,
                      size_t default_bytes,
                      void** ws_ptr,
                      size_t* ws_bytes) {
  if (ws_in.defined() && ws_in.numel() > 0) {
    TORCH_CHECK(ws_in.is_cuda() && ws_in.scalar_type() == torch::kByte &&
                    ws_in.is_contiguous(),
                "workspace must be a contiguous uint8 CUDA tensor");
    *ws_ptr = ws_in.data_ptr();
    *ws_bytes = static_cast<size_t>(ws_in.numel());
  } else {
    *ws_ptr = default_ptr;
    *ws_bytes = default_bytes;
  }
}
}  // namespace

struct AcblasLtInt8Gemm::Impl {
  bool linear = false;
  acblaslt::Plan* plan = nullptr;  // fixed-shape mode
  torch::Tensor A, W, acc, ws;
  int64_t M = 0, N = 0, K = 0;

  // Linear mode state.
  torch::Tensor weight;
  int64_t pick = 0;
  void* ws_ptr = nullptr;
  size_t ws_bytes = 0;
  std::timed_mutex plan_mu;
  std::unordered_map<uint64_t, acblaslt::Plan*> plans;
  std::vector<acblaslt::Plan*> owned;
};

AcblasLtInt8Gemm::AcblasLtInt8Gemm(torch::Tensor A,
                                   torch::Tensor W,
                                   torch::Tensor acc,
                                   torch::Tensor workspace,
                                   int64_t pick)
    : impl_(new Impl()) {
  TORCH_CHECK(A.is_cuda() && W.is_cuda() && acc.is_cuda() && workspace.is_cuda(),
              "acblasLt INT8 tensors must be CUDA");
  TORCH_CHECK(A.scalar_type() == torch::kChar && W.scalar_type() == torch::kChar,
              "A/W must be int8");
  TORCH_CHECK(acc.scalar_type() == torch::kInt, "acc must be int32");
  TORCH_CHECK(A.dim() == 2 && W.dim() == 2 && acc.dim() == 2, "A/W/acc must be 2D");
  TORCH_CHECK(A.is_contiguous() && W.is_contiguous() && acc.is_contiguous(),
              "A/W/acc must be contiguous");

  const int64_t M = A.size(0), K = A.size(1), N = W.size(0);
  TORCH_CHECK(W.size(1) == K && acc.size(0) == M && acc.size(1) == N,
              "shape mismatch: A=[", M, ",", K, "] W=[", N, ",", K,
              "] acc=[", acc.size(0), ",", acc.size(1), "]");
  impl_->A = A;
  impl_->W = W;
  impl_->acc = acc;
  impl_->ws = workspace;
  impl_->M = M;
  impl_->N = N;
  impl_->K = K;

  std::string err;
  TORCH_CHECK(acblaslt::ensureLoaded(&err), "acblasLt unavailable: ", err);
  impl_->plan = acblaslt::createPlan(A.data_ptr(),
                                     W.data_ptr(),
                                     acc.data_ptr(),
                                     M,
                                     N,
                                     K,
                                     workspace.data_ptr(),
                                     static_cast<size_t>(workspace.numel()),
                                     pick,
                                     &err);
  TORCH_CHECK(impl_->plan != nullptr, "acblasLt plan: ", err);
}

AcblasLtInt8Gemm::AcblasLtInt8Gemm(torch::Tensor W,
                                   torch::Tensor workspace,
                                   int64_t pick)
    : impl_(new Impl()) {
  TORCH_CHECK(W.is_cuda() && workspace.is_cuda(), "W/workspace must be CUDA");
  TORCH_CHECK(W.scalar_type() == torch::kChar, "W must be int8");
  TORCH_CHECK(W.dim() == 2 && W.is_contiguous(), "W must be contiguous 2D");
  impl_->linear = true;
  impl_->weight = W;
  impl_->ws = workspace;
  impl_->ws_ptr = workspace.data_ptr();
  impl_->ws_bytes = static_cast<size_t>(workspace.numel());
  impl_->N = W.size(0);
  impl_->K = W.size(1);
  impl_->pick = pick;
  std::string err;
  TORCH_CHECK(acblaslt::ensureLoaded(&err), "acblasLt unavailable: ", err);
}

AcblasLtInt8Gemm::~AcblasLtInt8Gemm() {
  if (impl_->linear) {
    for (auto* p : impl_->owned) {
      acblaslt::destroyPlan(p);
    }
  } else {
    acblaslt::destroyPlan(impl_->plan);
  }
  delete impl_;
}

void AcblasLtInt8Gemm::run(torch::Tensor act_scale,
                           torch::Tensor w_scale,
                           torch::Tensor out,
                           int64_t rows,
                           torch::Tensor bias) {
  TORCH_CHECK(!impl_->linear, "run() is for fixed-shape mode");
  const int64_t n_cols = impl_->N;
  TORCH_CHECK(rows > 0 && rows <= impl_->M, "rows must be in (0, M], got ", rows,
              " M=", impl_->M);
  TORCH_CHECK(act_scale.is_cuda() && act_scale.scalar_type() == torch::kFloat &&
                  act_scale.is_contiguous() && act_scale.numel() == rows,
              "act_scale must be contiguous fp32 [rows]");
  TORCH_CHECK(w_scale.is_cuda() && w_scale.scalar_type() == torch::kFloat &&
                  w_scale.is_contiguous() && w_scale.numel() == n_cols,
              "w_scale must be contiguous fp32 [N]");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 &&
                  out.is_contiguous() && out.numel() == rows * n_cols,
              "out must be contiguous bf16 [rows, N]");
  const bool has_bias = bias.defined() && bias.numel() > 0;
  if (has_bias) {
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kBFloat16 &&
                    bias.is_contiguous() && bias.numel() == n_cols,
                "bias must be contiguous bf16 [N]");
  }

  std::string err;
  const bool ok = acblaslt::runPlanStored(impl_->plan,
                                    act_scale.data_ptr(),
                                    w_scale.data_ptr(),
                                    out.data_ptr(),
                                    has_bias ? bias.data_ptr() : nullptr,
                                    has_bias,
                                    rows,
                                    reinterpret_cast<void*>(GET_CURRENT_STREAM()),
                                    &err);
  TORCH_CHECK(ok, err);
}

void AcblasLtInt8Gemm::run_gemm() {
  TORCH_CHECK(!impl_->linear, "run_gemm() is for fixed-shape mode");
  std::string err;
  const bool ok = acblaslt::runGemm(
      impl_->plan, reinterpret_cast<void*>(GET_CURRENT_STREAM()), &err);
  TORCH_CHECK(ok, err);
}

torch::Tensor AcblasLtInt8Gemm::run_fast(torch::Tensor q,
                                         torch::Tensor q_scale,
                                         torch::Tensor w_scale,
                                         torch::Tensor acc,
                                         torch::Tensor out,
                                         torch::Tensor bias,
                                         torch::Tensor workspace) {
  TORCH_CHECK(impl_->linear, "run_fast() requires linear mode");
  const int64_t n = impl_->N;
  const int64_t k = impl_->K;
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kChar && q.dim() == 2 &&
                  q.size(1) == k && q.is_contiguous(),
              "q must be contiguous int8 [rows, K]");
  TORCH_CHECK(q_scale.is_cuda() && q_scale.scalar_type() == torch::kFloat &&
                  q_scale.is_contiguous() && q_scale.numel() == q.size(0),
              "q_scale must be contiguous fp32 [rows]");
  TORCH_CHECK(w_scale.is_cuda() && w_scale.scalar_type() == torch::kFloat &&
                  w_scale.is_contiguous() && w_scale.numel() == n,
              "w_scale must be contiguous fp32 [N]");
  TORCH_CHECK(acc.is_cuda() && acc.scalar_type() == torch::kInt && acc.dim() == 2 &&
                  acc.size(1) == n && acc.is_contiguous(),
              "acc must be contiguous int32 [rows, N]");

  const int64_t rows = q.size(0);
  int64_t pad = padRows(rows);
  torch::Tensor q_pad = q;
  if (pad > rows) {
    if (q.storage_offset() == 0 &&
        q.storage().nbytes() >= static_cast<size_t>(pad * k)) {
      q_pad = q.as_strided({pad, k}, {k, 1});
    } else {
      pad = rows;
    }
  }
  TORCH_CHECK(acc.size(0) >= pad, "acc rows ", acc.size(0), " < padded M ", pad);

  void* ws_ptr = nullptr;
  size_t ws_bytes = 0;
  resolveWorkspace(workspace, impl_->ws_ptr, impl_->ws_bytes, &ws_ptr, &ws_bytes);
  if (traceEnabled()) {
    std::fprintf(stderr,
                 "[acb-trace] gemm_begin n=%lld k=%lld rows=%lld pad=%lld q=%p acc=%p ws=%p stream=%lld\n",
                 (long long)n, (long long)k, (long long)rows, (long long)pad,
                 q_pad.data_ptr(), acc.data_ptr(), ws_ptr,
                 (long long)GET_CURRENT_STREAM());
  }

  // Plans are shared by every thread: the vendor object count must stay
  // bounded by (layers x pads), not (layers x pads x engine threads).
  const uint64_t key = static_cast<uint64_t>(pad);
  acblaslt::Plan* plan = nullptr;
  {
    std::lock_guard<std::timed_mutex> lock(impl_->plan_mu);
    auto it = impl_->plans.find(key);
    if (it != impl_->plans.end()) {
      plan = it->second;
    } else {
      std::string err;
      plan = acblaslt::createPlan(q_pad.data_ptr(),
                                  impl_->weight.data_ptr(),
                                  acc.data_ptr(),
                                  pad,
                                  n,
                                  k,
                                  ws_ptr,
                                  ws_bytes,
                                  impl_->pick,
                                  &err);
      TORCH_CHECK(plan != nullptr, "acblasLt plan: ", err);
      impl_->plans.emplace(key, plan);
      impl_->owned.push_back(plan);
    }
  }
  torch::Tensor output = out;
  if (!output.defined() || output.numel() == 0) {
    output = torch::empty({rows, n}, q.options().dtype(torch::kBFloat16));
  } else {
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == torch::kBFloat16 &&
                    output.is_contiguous() && output.numel() == rows * n,
                "out must be contiguous bf16 [rows, N]");
  }
  const bool has_bias = bias.defined() && bias.numel() > 0;
  if (has_bias) {
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kBFloat16 &&
                    bias.is_contiguous() && bias.numel() == n,
                "bias must be contiguous bf16 [N]");
  }

  std::string err;
  const bool ok = acblaslt::runPlan(plan,
                                    q_scale.data_ptr(),
                                    w_scale.data_ptr(),
                                    output.data_ptr(),
                                    has_bias ? bias.data_ptr() : nullptr,
                                    has_bias,
                                    rows,
                                    q_pad.data_ptr(),
                                    acc.data_ptr(),
                                    ws_ptr,
                                    ws_bytes,
                                    reinterpret_cast<void*>(GET_CURRENT_STREAM()),
                                    &err);
  TORCH_CHECK(ok, err);
  if (traceEnabled()) {
    std::fprintf(stderr, "[acb-trace] fast_done rows=%lld\n", static_cast<long long>(rows));
  }
  return output;
}

void AcblasLtInt8Gemm::run_gemm_fast(torch::Tensor q,
                                    torch::Tensor acc,
                                    torch::Tensor workspace) {
  TORCH_CHECK(impl_->linear, "run_gemm_fast() requires linear mode");
  const int64_t n = impl_->N;
  const int64_t k = impl_->K;
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kChar && q.dim() == 2 &&
                  q.size(1) == k && q.is_contiguous(),
              "q must be contiguous int8 [rows, K]");
  TORCH_CHECK(acc.is_cuda() && acc.scalar_type() == torch::kInt && acc.dim() == 2 &&
                  acc.size(1) == n && acc.is_contiguous(),
              "acc must be contiguous int32 [rows, N]");

  const int64_t rows = q.size(0);
  int64_t pad = padRows(rows);
  torch::Tensor q_pad = q;
  if (pad > rows) {
    if (q.storage_offset() == 0 &&
        q.storage().nbytes() >= static_cast<size_t>(pad * k)) {
      q_pad = q.as_strided({pad, k}, {k, 1});
    } else {
      pad = rows;
    }
  }
  TORCH_CHECK(acc.size(0) >= pad, "acc rows ", acc.size(0), " < padded M ", pad);

  void* ws_ptr = nullptr;
  size_t ws_bytes = 0;
  resolveWorkspace(workspace, impl_->ws_ptr, impl_->ws_bytes, &ws_ptr, &ws_bytes);
  if (traceEnabled()) {
    std::fprintf(stderr,
                 "[acb-trace] gemm_begin n=%lld k=%lld rows=%lld pad=%lld q=%p acc=%p ws=%p stream=%lld\n",
                 (long long)n, (long long)k, (long long)rows, (long long)pad,
                 q_pad.data_ptr(), acc.data_ptr(), ws_ptr,
                 (long long)GET_CURRENT_STREAM());
  }

  // Plans are shared by every thread: the vendor object count must stay
  // bounded by (layers x pads), not (layers x pads x engine threads).
  const uint64_t key = static_cast<uint64_t>(pad);
  acblaslt::Plan* plan = nullptr;
  {
    std::lock_guard<std::timed_mutex> lock(impl_->plan_mu);
    auto it = impl_->plans.find(key);
    if (it != impl_->plans.end()) {
      plan = it->second;
    } else {
      std::string err;
      plan = acblaslt::createPlan(q_pad.data_ptr(),
                                  impl_->weight.data_ptr(),
                                  acc.data_ptr(),
                                  pad,
                                  n,
                                  k,
                                  ws_ptr,
                                  ws_bytes,
                                  impl_->pick,
                                  &err);
      TORCH_CHECK(plan != nullptr, "acblasLt plan: ", err);
      impl_->plans.emplace(key, plan);
      impl_->owned.push_back(plan);
    }
  }
  std::string err;
  const bool ok = acblaslt::runGemmWith(plan,
                                        q_pad.data_ptr(),
                                        acc.data_ptr(),
                                        ws_ptr,
                                        ws_bytes,
                                        reinterpret_cast<void*>(GET_CURRENT_STREAM()),
                                        &err);
  TORCH_CHECK(ok, err);
  if (traceEnabled()) {
    std::fprintf(stderr, "[acb-trace] gemm_done rows=%lld\n", static_cast<long long>(rows));
  }
}

torch::Tensor AcblasLtInt8Gemm::run_fast_alloc(torch::Tensor q,
                                               torch::Tensor q_scale,
                                               torch::Tensor w_scale,
                                               torch::Tensor bias,
                                               torch::Tensor workspace) {
  return run_fast_into(q, q_scale, w_scale, bias, workspace, {});
}

torch::Tensor AcblasLtInt8Gemm::run_fast_into(
    torch::Tensor q, torch::Tensor q_scale, torch::Tensor w_scale,
    torch::Tensor bias, torch::Tensor workspace, torch::Tensor out) {
  TORCH_CHECK(impl_->linear, "run_fast_alloc() requires linear mode");
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kChar && q.dim() == 2 &&
                  q.size(1) == impl_->K && q.is_contiguous(),
              "q must be contiguous int8 [rows, K]");
  const int64_t rows = q.size(0);
  int64_t pad = padRows(rows);
  if (pad > rows) {
    if (!(q.storage_offset() == 0 &&
          q.storage().nbytes() >= static_cast<size_t>(pad * impl_->K))) {
      pad = rows;
    }
  }
  torch::Tensor acc, scratch_q, scratch_scale;
  if (!acquire_scratch(pad, impl_->K, impl_->N, q.options(), &scratch_q, &scratch_scale, &acc)) {
    acc = torch::empty({pad, impl_->N}, q.options().dtype(torch::kInt));
  }
  return run_fast(q, q_scale, w_scale, acc, out, bias, workspace);
}

torch::Tensor AcblasLtInt8Gemm::forward_bf16(torch::Tensor x,
                                             torch::Tensor w_scale,
                                             torch::Tensor bias,
                                             torch::Tensor workspace) {
  TORCH_CHECK(impl_->linear, "forward_bf16() requires linear mode");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 &&
                  x.size(1) == impl_->K && x.is_contiguous(),
              "x must be contiguous bf16 [rows, K]");
  const int64_t rows = x.size(0);
  if (rows == 0) {
    return torch::empty({0, impl_->N}, x.options().dtype(torch::kBFloat16));
  }
  const int64_t pad = padRows(rows);
  torch::Tensor q, q_scale, scratch_acc;
  if (!acquire_scratch(pad, impl_->K, impl_->N, x.options(), &q, &q_scale, &scratch_acc)) {
    q = torch::empty({pad, impl_->K}, x.options().dtype(torch::kChar));
    q_scale = torch::empty({pad, 1}, x.options().dtype(torch::kFloat));
  }
  invokeAcblasltInt8Quant(x.data_ptr(),
                          static_cast<int8_t*>(q.data_ptr()),
                          static_cast<float*>(q_scale.data_ptr()),
                          static_cast<int>(rows),
                          static_cast<int>(impl_->K),
                          reinterpret_cast<cudaStream_t>(GET_CURRENT_STREAM()));
  return run_fast_alloc(q.narrow(0, 0, rows),
                        q_scale.narrow(0, 0, rows),
                        w_scale,
                        bias,
                        workspace);
}

torch::Tensor AcblasLtInt8Gemm::forward_rmsnorm_bf16(torch::Tensor x,
                                                   torch::Tensor gamma,
                                                   double        eps,
                                                   torch::Tensor w_scale,
                                                   torch::Tensor bias,
                                                   torch::Tensor workspace) {
  return rmsnorm_into(x, gamma, eps, w_scale, bias, workspace, {});
}

torch::Tensor AcblasLtInt8Gemm::rmsnorm_into(
    torch::Tensor x, torch::Tensor gamma, double eps, torch::Tensor w_scale,
    torch::Tensor bias, torch::Tensor workspace, torch::Tensor out) {
  TORCH_CHECK(impl_->linear, "forward_rmsnorm_bf16() requires linear mode");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 &&
                  x.size(1) == impl_->K && x.is_contiguous(),
              "x must be contiguous bf16 [rows, K]");
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == torch::kBFloat16 &&
                  gamma.dim() == 1 && gamma.size(0) == impl_->K &&
                  gamma.is_contiguous(),
              "gamma must be contiguous bf16 [K]");
  const int64_t rows = x.size(0);
  if (rows == 0) {
    return torch::empty({0, impl_->N}, x.options().dtype(torch::kBFloat16));
  }
  const int64_t pad = padRows(rows);
  torch::Tensor q, q_scale, scratch_acc;
  if (!acquire_scratch(pad, impl_->K, impl_->N, x.options(), &q, &q_scale, &scratch_acc)) {
    q = torch::empty({pad, impl_->K}, x.options().dtype(torch::kChar));
    q_scale = torch::empty({pad, 1}, x.options().dtype(torch::kFloat));
  }
  invokeAcblasltInt8RmsnormQuant(x.data_ptr(),
                                 gamma.data_ptr(),
                                 static_cast<int8_t*>(q.data_ptr()),
                                 static_cast<float*>(q_scale.data_ptr()),
                                 static_cast<float>(eps),
                                 static_cast<int>(rows),
                                 static_cast<int>(impl_->K),
                                 reinterpret_cast<cudaStream_t>(GET_CURRENT_STREAM()));
  return run_fast_into(q.narrow(0, 0, rows), q_scale.narrow(0, 0, rows),
                       w_scale, bias, workspace, out);
}

std::tuple<torch::Tensor, torch::Tensor, int64_t>
AcblasLtInt8Gemm::forward_rmsnorm_int32(torch::Tensor x,
                                        torch::Tensor gamma,
                                        double        eps,
                                        torch::Tensor workspace) {
  TORCH_CHECK(impl_->linear, "forward_rmsnorm_int32() requires linear mode");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 &&
                  x.size(1) == impl_->K && x.is_contiguous(),
              "x must be contiguous bf16 [rows, K]");
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == torch::kBFloat16 &&
                  gamma.dim() == 1 && gamma.size(0) == impl_->K &&
                  gamma.is_contiguous(),
              "gamma must be contiguous bf16 [K]");
  const int64_t rows = x.size(0);
  TORCH_CHECK(rows > 0, "no tokens to fuse");
  const int64_t pad = padRows(rows);
  torch::Tensor q, q_scale, scratch_acc;
  if (!acquire_scratch(pad, impl_->K, impl_->N, x.options(), &q, &q_scale, &scratch_acc)) {
    q = torch::empty({pad, impl_->K}, x.options().dtype(torch::kChar));
    q_scale = torch::empty({pad, 1}, x.options().dtype(torch::kFloat));
  }
  auto acc = torch::empty({pad, impl_->N}, x.options().dtype(torch::kInt));
  invokeAcblasltInt8RmsnormQuant(x.data_ptr(),
                                 gamma.data_ptr(),
                                 static_cast<int8_t*>(q.data_ptr()),
                                 static_cast<float*>(q_scale.data_ptr()),
                                 static_cast<float>(eps),
                                 static_cast<int>(rows),
                                 static_cast<int>(impl_->K),
                                 reinterpret_cast<cudaStream_t>(GET_CURRENT_STREAM()));
  run_gemm_fast(q.narrow(0, 0, rows), acc, workspace);
  return {acc, q_scale.narrow(0, 0, rows), rows};
}

torch::Tensor AcblasLtInt8Gemm::mlp_tail(torch::Tensor acc,
                                         torch::Tensor act_scale,
                                         torch::Tensor up_w_scale,
                                         torch::Tensor up_bias,
                                         torch::Tensor residual,
                                         torch::Tensor down_w_scale,
                                         torch::Tensor down_bias,
                                         int64_t       rows,
                                         torch::Tensor workspace) {
  return mlp_tail_impl(
    acc, act_scale, up_w_scale,
    up_bias, residual, down_w_scale,
    down_bias, rows, workspace,
    nullptr);
}

torch::Tensor AcblasLtInt8Gemm::mlp_tail_impl(
    torch::Tensor acc, torch::Tensor act_scale, torch::Tensor up_w_scale,
    torch::Tensor up_bias, torch::Tensor residual, torch::Tensor down_w_scale,
    torch::Tensor down_bias, int64_t rows, torch::Tensor workspace,
    NextProjection* next, torch::Tensor destination) {
  TORCH_CHECK(impl_->linear, "mlp_tail() requires linear mode");
  const int64_t n = impl_->N;
  const int64_t k = impl_->K;
  TORCH_CHECK(rows > 0, "rows must be positive");
  TORCH_CHECK(acc.is_cuda() && acc.scalar_type() == torch::kInt && acc.dim() == 2 &&
                  acc.size(1) == 2 * k && acc.size(0) >= rows && acc.is_contiguous(),
              "acc must be contiguous int32 [>=rows, 2K]");
  TORCH_CHECK(act_scale.is_cuda() && act_scale.scalar_type() == torch::kFloat &&
                  act_scale.is_contiguous() && act_scale.numel() >= rows,
              "act_scale must be contiguous fp32 [rows]");
  TORCH_CHECK(up_w_scale.is_cuda() && up_w_scale.scalar_type() == torch::kFloat &&
                  up_w_scale.is_contiguous() && up_w_scale.numel() == 2 * k,
              "up_w_scale must be contiguous fp32 [2K]");
  const bool has_up_bias = up_bias.defined() && up_bias.numel() > 0;
  if (has_up_bias) {
    TORCH_CHECK(up_bias.is_cuda() && up_bias.scalar_type() == torch::kBFloat16 &&
                    up_bias.is_contiguous() && up_bias.numel() == 2 * k,
                "up_bias must be contiguous bf16 [2K]");
  }
  TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == torch::kBFloat16 &&
                  residual.dim() == 2 && residual.size(0) == rows &&
                  residual.size(1) == n && residual.is_contiguous(),
              "residual must be contiguous bf16 [rows, N]");
  TORCH_CHECK(down_w_scale.is_cuda() && down_w_scale.scalar_type() == torch::kFloat &&
                  down_w_scale.is_contiguous() && down_w_scale.numel() == n,
              "down_w_scale must be contiguous fp32 [N]");
  const bool has_down_bias = down_bias.defined() && down_bias.numel() > 0;
  if (has_down_bias) {
    TORCH_CHECK(down_bias.is_cuda() && down_bias.scalar_type() == torch::kBFloat16 &&
                    down_bias.is_contiguous() && down_bias.numel() == n,
                "down_bias must be contiguous bf16 [N]");
  }

  const int64_t pad = padRows(rows);
  torch::Tensor q, q_scale, acc2;
  if (!acquire_scratch(pad, k, n, acc.options(), &q, &q_scale, &acc2)) {
    q = torch::empty({pad, k}, acc.options().dtype(torch::kChar));
    q_scale = torch::empty({pad, 1}, acc.options().dtype(torch::kFloat));
    acc2 = torch::empty({pad, n}, acc.options());
  }
  auto out = destination.defined() ? destination : torch::empty({rows, n}, residual.options());
  invokeAcblasltInt8SiluMulQuantFromAcc(
      acc.data_ptr<int32_t>(),
      act_scale.data_ptr<float>(),
      up_w_scale.data_ptr<float>(),
      has_up_bias ? up_bias.data_ptr() : nullptr,
      static_cast<int8_t*>(q.data_ptr()),
      static_cast<float*>(q_scale.data_ptr()),
      static_cast<int>(rows),
      static_cast<int>(2 * k),
      has_up_bias,
      (k % 8) != 0,
      reinterpret_cast<cudaStream_t>(GET_CURRENT_STREAM()));
  run_gemm_fast(q.narrow(0, 0, rows), acc2, workspace);
  if (next) {
    // Down GEMM has consumed q. Reuse its storage for the narrower QKV
    // input, but keep a distinct scale so the Down scale stays read-only.
    auto input = q.view({-1}).narrow(0, 0, pad * n).view({pad, n});
    auto scale = torch::empty({rows, 1}, q_scale.options());
    invokeQwen3DownNormQuant(
        acc2.data_ptr<int32_t>(), q_scale.data_ptr<float>(), down_w_scale.data_ptr<float>(),
        residual.data_ptr(), next->gamma.data_ptr(), out.data_ptr(), input.data_ptr<int8_t>(),
        scale.data_ptr<float>(), static_cast<float>(next->eps), static_cast<int>(rows),
        reinterpret_cast<cudaStream_t>(GET_CURRENT_STREAM()));
    next->output = next->op.run_fast_into(input.narrow(0, 0, rows), scale,
                                          next->weight_scale, {}, workspace, next->output);
    return out;
  }
  invokeAcblasltInt8DequantAdd(
      acc2.data_ptr<int32_t>(),
      q_scale.data_ptr<float>(),
      down_w_scale.data_ptr<float>(),
      has_down_bias ? down_bias.data_ptr() : nullptr,
      residual.data_ptr(),
      out.data_ptr(),
      static_cast<int>(rows),
      static_cast<int>(n),
      has_down_bias,
      reinterpret_cast<cudaStream_t>(GET_CURRENT_STREAM()));
  return out;
}

torch::Tensor AcblasLtInt8Gemm::mlp_block(AcblasLtInt8Gemm& up,
                                          torch::Tensor     x,
                                          torch::Tensor     gamma,
                                          double            eps,
                                          torch::Tensor     up_w_scale,
                                          torch::Tensor     up_bias,
                                          torch::Tensor     residual,
                                          torch::Tensor     down_w_scale,
                                          torch::Tensor     down_bias,
                                          torch::Tensor     workspace) {
  auto state = up.forward_rmsnorm_int32(x, gamma, eps, workspace);
  return mlp_tail(std::get<0>(state),
                  std::get<1>(state),
                  up_w_scale,
                  up_bias,
                  residual,
                  down_w_scale,
                  down_bias,
                  std::get<2>(state),
                  workspace);
}

std::tuple<torch::Tensor, torch::Tensor, int64_t, torch::Tensor>
AcblasLtInt8Gemm::add_rmsnorm_int32(torch::Tensor residual,
                                    torch::Tensor x,
                                    torch::Tensor gamma,
                                    double        eps,
                                    torch::Tensor workspace) {
  TORCH_CHECK(impl_->linear, "add_rmsnorm_int32() requires linear mode");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 &&
                  x.size(1) == impl_->K && x.is_contiguous(),
              "x must be contiguous bf16 [rows, K]");
  TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == torch::kBFloat16 &&
                  residual.dim() == 2 && residual.is_contiguous() &&
                  residual.sizes() == x.sizes(),
              "residual must be contiguous bf16 [rows, K]");
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == torch::kBFloat16 &&
                  gamma.dim() == 1 && gamma.size(0) == impl_->K &&
                  gamma.is_contiguous(),
              "gamma must be contiguous bf16 [K]");
  const int64_t rows = x.size(0);
  TORCH_CHECK(rows > 0, "no tokens to fuse");
  const int64_t pad = padRows(rows);
  torch::Tensor q, q_scale, scratch_acc;
  if (!acquire_scratch(pad, impl_->K, impl_->N, x.options(), &q, &q_scale, &scratch_acc)) {
    q = torch::empty({pad, impl_->K}, x.options().dtype(torch::kChar));
    q_scale = torch::empty({pad, 1}, x.options().dtype(torch::kFloat));
  }
  auto hidden = torch::empty({rows, impl_->K}, x.options());
  auto acc = torch::empty({pad, impl_->N}, x.options().dtype(torch::kInt));
  invokeAcblasltInt8AddRmsnormQuant(residual.data_ptr(),
                                    x.data_ptr(),
                                    gamma.data_ptr(),
                                    hidden.data_ptr(),
                                    static_cast<int8_t*>(q.data_ptr()),
                                    static_cast<float*>(q_scale.data_ptr()),
                                    static_cast<float>(eps),
                                    static_cast<int>(rows),
                                    static_cast<int>(impl_->K),
                                    reinterpret_cast<cudaStream_t>(GET_CURRENT_STREAM()));
  run_gemm_fast(q.narrow(0, 0, rows), acc, workspace);
  return {acc, q_scale.narrow(0, 0, rows), rows, hidden};
}

torch::Tensor AcblasLtInt8Gemm::mlp_block_add(AcblasLtInt8Gemm& up,
                                              torch::Tensor     residual,
                                              torch::Tensor     x,
                                              torch::Tensor     gamma,
                                              double            eps,
                                              torch::Tensor     up_w_scale,
                                              torch::Tensor     up_bias,
                                              torch::Tensor     down_w_scale,
                                              torch::Tensor     down_bias,
                                              torch::Tensor     workspace) {
  auto state = up.add_rmsnorm_int32(residual, x, gamma, eps, workspace);
  return mlp_tail(std::get<0>(state),
                  std::get<1>(state),
                  up_w_scale,
                  up_bias,
                  std::get<3>(state),
                  down_w_scale,
                  down_bias,
                  std::get<2>(state),
                  workspace);
}

torch::Tensor AcblasLtInt8Gemm::mlp_block_from_attn(AcblasLtInt8Gemm& o,
                                                    AcblasLtInt8Gemm& up,
                                                    torch::Tensor     x,
                                                    torch::Tensor     o_w_scale,
                                                    torch::Tensor     o_bias,
                                                    torch::Tensor     residual,
                                                    torch::Tensor     gamma,
                                                    double            eps,
                                                    torch::Tensor     up_w_scale,
                                                    torch::Tensor     up_bias,
                                                    torch::Tensor     down_w_scale,
                                                    torch::Tensor     down_bias,
                                                    torch::Tensor     workspace) {
  return mlp_block_from_attn_impl(
    o, up, x,
    o_w_scale, o_bias, residual,
    gamma, eps, up_w_scale,
    up_bias, down_w_scale, down_bias,
    workspace, nullptr);
}

std::pair<torch::Tensor, torch::Tensor> AcblasLtInt8Gemm::mlp_block_from_attn_next(
    AcblasLtInt8Gemm& o, AcblasLtInt8Gemm& up, torch::Tensor x,
    torch::Tensor o_w_scale, torch::Tensor o_bias, torch::Tensor residual,
    torch::Tensor gamma, double eps, torch::Tensor up_w_scale,
    torch::Tensor up_bias, torch::Tensor down_w_scale, torch::Tensor down_bias,
    torch::Tensor workspace, AcblasLtInt8Gemm& next_qkv, torch::Tensor next_gamma,
    double next_eps, torch::Tensor next_w_scale) {
  TORCH_CHECK(impl_->N == 1024 && impl_->K == 3072 && x.dim() == 2 &&
              x.size(0) > 0 && x.size(0) <= 4096 && next_qkv.impl_->linear &&
              next_qkv.impl_->K == 1024 && next_qkv.impl_->N == 4096 &&
              next_qkv.impl_->weight.device() == x.device() &&
              next_gamma.device() == x.device() && next_gamma.scalar_type() == torch::kBFloat16 &&
              next_gamma.is_contiguous() && next_gamma.dim() == 1 && next_gamma.numel() == 1024 &&
              next_w_scale.device() == x.device() && next_w_scale.scalar_type() == torch::kFloat &&
              next_w_scale.is_contiguous() && next_w_scale.numel() == 4096 &&
              (!down_bias.defined() || down_bias.numel() == 0),
              "invalid Qwen3 down to QKV projection");
  NextProjection next{next_qkv, next_gamma, next_eps, next_w_scale, {}};
  auto h = mlp_block_from_attn_impl(
    o, up, x,
    o_w_scale, o_bias, residual,
    gamma, eps, up_w_scale,
    up_bias, down_w_scale, down_bias,
    workspace, &next);
  return {h, next.output};
}

torch::Tensor AcblasLtInt8Gemm::mlp_block_from_attn_impl(
    AcblasLtInt8Gemm& o, AcblasLtInt8Gemm& up, torch::Tensor x,
    torch::Tensor o_w_scale, torch::Tensor o_bias, torch::Tensor residual,
    torch::Tensor gamma, double eps, torch::Tensor up_w_scale,
    torch::Tensor up_bias, torch::Tensor down_w_scale, torch::Tensor down_bias,
    torch::Tensor workspace, NextProjection* next, torch::Tensor destination) {
  TORCH_CHECK(impl_->linear && o.impl_->linear && up.impl_->linear,
              "mlp_block_from_attn() requires linear-mode ops");
  const int64_t k_hidden = o.impl_->N;  // attention output width == up K
  TORCH_CHECK(up.impl_->K == k_hidden,
              "o_proj output width must equal the up projection K");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 &&
                  x.size(1) == o.impl_->K && x.is_contiguous(),
              "x must be contiguous bf16 [rows, o.K]");
  const int64_t rows = x.size(0);
  TORCH_CHECK(rows > 0, "no tokens to fuse");
  TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == torch::kBFloat16 &&
                  residual.dim() == 2 && residual.size(1) == k_hidden &&
                  residual.is_contiguous(),
              "residual must be contiguous bf16 [rows, K]");
  TORCH_CHECK(o_w_scale.is_cuda() && o_w_scale.scalar_type() == torch::kFloat &&
                  o_w_scale.is_contiguous() && o_w_scale.numel() == k_hidden,
              "o_w_scale must be contiguous fp32 [K]");
  const bool has_o_bias = o_bias.defined() && o_bias.numel() > 0;
  if (has_o_bias) {
    TORCH_CHECK(o_bias.is_cuda() && o_bias.scalar_type() == torch::kBFloat16 &&
                    o_bias.is_contiguous() && o_bias.numel() == k_hidden,
                "o_bias must be contiguous bf16 [K]");
  }
  TORCH_CHECK(gamma.is_cuda() && gamma.scalar_type() == torch::kBFloat16 &&
                  gamma.dim() == 1 && gamma.size(0) == k_hidden &&
                  gamma.is_contiguous(),
              "gamma must be contiguous bf16 [K]");

  const int64_t pad = padRows(rows);
  torch::Tensor q_o, s_o, acc_o;
  if (!acquire_scratch(pad, o.impl_->K, o.impl_->N, x.options(),
                       &q_o, &s_o, &acc_o)) {
    q_o = torch::empty({pad, o.impl_->K}, x.options().dtype(torch::kChar));
    s_o = torch::empty({pad, 1}, x.options().dtype(torch::kFloat));
    acc_o = torch::empty({pad, o.impl_->N}, x.options().dtype(torch::kInt));
  }
  torch::Tensor q_u, s_u, acc_u;
  if (!acquire_scratch(pad, up.impl_->K, up.impl_->N, x.options(),
                       &q_u, &s_u, &acc_u)) {
    q_u = torch::empty({pad, up.impl_->K}, x.options().dtype(torch::kChar));
    s_u = torch::empty({pad, 1}, x.options().dtype(torch::kFloat));
    acc_u = torch::empty({pad, up.impl_->N}, x.options().dtype(torch::kInt));
  }

  invokeAcblasltInt8Quant(x.data_ptr(),
                          static_cast<int8_t*>(q_o.data_ptr()),
                          static_cast<float*>(s_o.data_ptr()),
                          static_cast<int>(rows),
                          static_cast<int>(o.impl_->K),
                          reinterpret_cast<cudaStream_t>(GET_CURRENT_STREAM()));
  o.run_gemm_fast(q_o.narrow(0, 0, rows), acc_o, workspace);

  auto hidden = torch::empty({rows, k_hidden}, residual.options());
  invokeAcblasltInt8DequantAddRmsnormQuant(
      acc_o.data_ptr<int32_t>(),
      s_o.data_ptr<float>(),
      o_w_scale.data_ptr<float>(),
      has_o_bias ? o_bias.data_ptr() : nullptr,
      residual.data_ptr(),
      gamma.data_ptr(),
      hidden.data_ptr(),
      static_cast<int8_t*>(q_u.data_ptr()),
      static_cast<float*>(s_u.data_ptr()),
      static_cast<float>(eps),
      static_cast<int>(rows),
      static_cast<int>(k_hidden),
      has_o_bias,
      reinterpret_cast<cudaStream_t>(GET_CURRENT_STREAM()));

  up.run_gemm_fast(q_u.narrow(0, 0, rows), acc_u, workspace);
  return mlp_tail_impl(acc_u,
                  s_u.narrow(0, 0, rows),
                  up_w_scale,
                  up_bias,
                  hidden,
                  down_w_scale,
                  down_bias,
                  rows,
                  workspace, next, destination);
}

torch::Tensor AcblasLtInt8Gemm::qwen3_chunked_qkv(
    torch::Tensor x, torch::Tensor gamma, double eps, torch::Tensor w_scale,
    torch::Tensor workspace, int64_t cap) {
  TORCH_CHECK(cap > 0 && cap <= 4096 && impl_->linear && impl_->K == 1024 && impl_->N == 4096 &&
                  x.dim() == 2 && x.size(0) > 0 && x.is_cuda() && x.device() == impl_->weight.device() &&
                  gamma.device() == x.device() && w_scale.device() == x.device(),
              "invalid Qwen3 chunked QKV");
  auto result = torch::empty({x.size(0), impl_->N}, x.options());
  for (int64_t start = 0; start < x.size(0); start += cap) {
    const auto rows = std::min(cap, x.size(0) - start);
    rmsnorm_into(x.narrow(0, start, rows), gamma, eps, w_scale, {}, workspace,
                 result.narrow(0, start, rows));
  }
  return result;
}

std::pair<torch::Tensor, torch::Tensor> AcblasLtInt8Gemm::qwen3_chunked_block(
    AcblasLtInt8Gemm& o, AcblasLtInt8Gemm& up, torch::Tensor x,
    torch::Tensor o_w_scale, torch::Tensor residual, torch::Tensor gamma,
    double eps, torch::Tensor up_w_scale, torch::Tensor down_w_scale,
    torch::Tensor workspace, int64_t cap, AcblasLtInt8Gemm* next_qkv,
    torch::Tensor next_gamma, double next_eps, torch::Tensor next_w_scale) {
  TORCH_CHECK(cap > 0 && cap <= 4096 && x.is_cuda() && x.dim() == 2 && x.size(0) > 0 &&
                  x.scalar_type() == torch::kBFloat16 && residual.dim() == 2 &&
                  residual.size(0) == x.size(0) && residual.device() == x.device() &&
                  impl_->linear && o.impl_->linear && up.impl_->linear &&
                  impl_->K == 3072 && impl_->N == 1024 && o.impl_->K == 2048 &&
                  o.impl_->N == 1024 && up.impl_->K == 1024 && up.impl_->N == 6144 &&
                  impl_->weight.device() == x.device() && o.impl_->weight.device() == x.device() &&
                  up.impl_->weight.device() == x.device() && o_w_scale.device() == x.device() &&
                  up_w_scale.device() == x.device() && down_w_scale.device() == x.device() &&
                  gamma.device() == x.device(),
              "invalid Qwen3 chunked block");
  if (next_qkv) {
    TORCH_CHECK(next_qkv->impl_->linear && next_qkv->impl_->K == 1024 &&
                    next_qkv->impl_->N == 4096 && next_qkv->impl_->weight.device() == x.device() &&
                    next_gamma.device() == x.device() && next_gamma.scalar_type() == torch::kBFloat16 &&
                    next_gamma.is_contiguous() && next_gamma.dim() == 1 && next_gamma.numel() == 1024 &&
                    next_w_scale.device() == x.device() && next_w_scale.scalar_type() == torch::kFloat &&
                    next_w_scale.is_contiguous() && next_w_scale.numel() == 4096,
                "invalid next projection for Qwen3 chunked block");
  }
  const int64_t m = x.size(0);
  auto hidden = torch::empty({m, 1024}, x.options());
  auto projected = torch::empty({next_qkv ? m : int64_t{0}, 4096}, x.options());
  // All input/output slices are contiguous along rows. The GEMM accumulator
  // may be padded, but only the valid rows are dequantized into each slice.
  for (int64_t start = 0; start < m; start += cap) {
    const auto rows = std::min(cap, m - start);
    auto run = [&](NextProjection* next) {
      mlp_block_from_attn_impl(o, up, x.narrow(0, start, rows), o_w_scale, {},
                               residual.narrow(0, start, rows), gamma, eps, up_w_scale, {},
                               down_w_scale, {}, workspace, next, hidden.narrow(0, start, rows));
    };
    if (next_qkv) {
      NextProjection next{*next_qkv, next_gamma, next_eps, next_w_scale,
                          projected.narrow(0, start, rows)};
      run(&next);
    } else {
      run(nullptr);
    }
  }
  return {hidden, projected};
}

int64_t AcblasLtInt8Gemm::algo() const {
  if (impl_->linear) {
    return -1;
  }
  return acblaslt::planAlgo(impl_->plan);
}

int64_t AcblasLtInt8Gemm::num_plans() const {
  if (!impl_->linear) {
    return impl_->plan != nullptr ? 1 : 0;
  }
  std::lock_guard<std::timed_mutex> lock(impl_->plan_mu);
  return static_cast<int64_t>(impl_->plans.size());
}

int64_t AcblasLtInt8Gemm::workspace_required() const {
  if (impl_->linear) {
    return 0;
  }
  return acblaslt::planWorkspaceRequired(impl_->plan);
}

}  // namespace rtp_llm
#endif

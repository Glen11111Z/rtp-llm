// Copyright 2026 Alibaba Group Holding Limited.
// SPDX-License-Identifier: Apache-2.0
#include "rtp_llm/models_py/bindings/ppu/acblaslt_runtime.h"

#ifdef USE_PPU
#include <acblasLt.h>
#include <acompute_version.h>
#include <hggc_library_types.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include <dlfcn.h>

#include "rtp_llm/models_py/bindings/ppu/kernels/acblaslt_int8_dequant.h"

namespace rtp_llm {
namespace acblaslt {

namespace {

constexpr int kMaxCandidates = 8;

// Plan creation touches vendor-global heuristic state that is not thread-safe:
// two executor threads warming up at once corrupt the heap (tcache double
// free). Creation is rare, so one process-wide lock is enough. Recursive so
// the failure path can call destroyPlan() while still holding it.
bool traceEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("PPU_ACB_TRACE");
    return v != nullptr && v[0] != '0';
  }();
  return on;
}

std::recursive_mutex& vendorMutex() {
  static std::recursive_mutex mu;
  return mu;
}

// The vendor heuristic depends only on the problem shape and workspace budget,
// but every 4 layer weights of a model only form 4 distinct (N, K) shapes. A
// new M bucket otherwise re-runs it 448 times (~66ms for large M, mostly
// cudaOccupancyMaxActiveBlocksPerMultiprocessor). Cache the usable results per
// solved problem so later layers build their plans from the same algo.
struct HeuristicKey {
  int64_t m = 0;
  int64_t n = 0;
  int64_t k = 0;
  size_t  ws_bytes = 0;
  bool operator==(const HeuristicKey& o) const {
    return m == o.m && n == o.n && k == o.k && ws_bytes == o.ws_bytes;
  }
};

struct HeuristicKeyHash {
  size_t operator()(const HeuristicKey& key) const {
    return std::hash<int64_t>()(key.m) * 1000003u ^
           std::hash<int64_t>()(key.n) * 10007u ^
           std::hash<int64_t>()(key.k) * 131u ^
           std::hash<size_t>()(key.ws_bytes);
  }
};

struct CachedHeuristics {
  int                                 n = 0;
  acblasLtMatmulHeuristicResult_t     results[kMaxCandidates];
};

std::unordered_map<HeuristicKey, CachedHeuristics, HeuristicKeyHash>&
heuristicCache() {
  static auto* cache = new std::unordered_map<HeuristicKey, CachedHeuristics,
                                              HeuristicKeyHash>();
  return *cache;
}

std::mutex& heuristicCacheMutex() {
  static auto* mu = new std::mutex();
  return *mu;
}

const char* statusName(acblasStatus_t s) {
  switch (s) {
    case ACBLAS_STATUS_SUCCESS:
      return "SUCCESS";
    case ACBLAS_STATUS_NOT_SUPPORTED:
      return "NOT_SUPPORTED";
    case ACBLAS_STATUS_INVALID_VALUE:
      return "INVALID_VALUE";
    case ACBLAS_STATUS_ALLOC_FAILED:
      return "ALLOC_FAILED";
    default:
      return "OTHER";
  }
}

// The Bazel action cannot see the PPU SDK install tree, so the shared object
// is resolved at runtime and every entry point is a function pointer.
struct Api {
  bool loaded = false;
  std::string error;
  decltype(&acblasLtCreate) create = nullptr;
  decltype(&acblasLtDestroy) destroy = nullptr;
  decltype(&acblasLtMatmulDescCreate) descCreate = nullptr;
  decltype(&acblasLtMatmulDescDestroy) descDestroy = nullptr;
  decltype(&acblasLtMatmulDescSetAttribute) descSetAttr = nullptr;
  decltype(&acblasLtMatrixLayoutCreate) layoutCreate = nullptr;
  decltype(&acblasLtMatrixLayoutDestroy) layoutDestroy = nullptr;
  decltype(&acblasLtMatmulPreferenceCreate) prefCreate = nullptr;
  decltype(&acblasLtMatmulPreferenceDestroy) prefDestroy = nullptr;
  decltype(&acblasLtMatmulPreferenceSetAttribute) prefSetAttr = nullptr;
  decltype(&acblasLtMatmulAlgoGetHeuristic) heuristic = nullptr;
  decltype(&acblasLtMatmul) matmul = nullptr;
};

template <typename Fn>
bool bindSym(void* lib, Fn& fn, const char* name, std::string* err) {
  fn = reinterpret_cast<Fn>(dlsym(lib, name));
  if (fn == nullptr) {
    *err = std::string("libacblasLt.so missing symbol ") + name;
    return false;
  }
  return true;
}

Api& api() {
  static Api a = [] {
    Api out;
    const char* env = std::getenv("RTP_LLM_ACBLASLT_LIB");
    const char* candidates[] = {
        env,
        "/usr/local/PPU_SDK/lib/libacblasLt.so",
        "libacblasLt.so",
    };
    void* lib = nullptr;
    const char* used = nullptr;
    for (const char* path : candidates) {
      if (path == nullptr || path[0] == '\0') {
        continue;
      }
      lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
      if (lib != nullptr) {
        used = path;
        break;
      }
    }
    if (lib == nullptr) {
      const char* e = dlerror();
      out.error = std::string("failed to dlopen libacblasLt.so: ") + (e ? e : "unknown");
      return out;
    }
    std::fprintf(stderr, "[acblaslt-int8] loaded %s\n", used);
    using VersionFn = size_t (*)();
    if (auto v = reinterpret_cast<VersionFn>(dlsym(lib, "acblasLtGetVersion"))) {
      std::fprintf(stderr, "[acblaslt-int8] libacblasLt version %zu (built with ACOMPUTE %d.%d.%d)\n",
                   v(), ACOMPUTE_MAJOR, ACOMPUTE_MINOR, ACOMPUTE_PATCHLEVEL);
    }
    bool ok = bindSym(lib, out.create, "acblasLtCreate", &out.error) &&
              bindSym(lib, out.destroy, "acblasLtDestroy", &out.error) &&
              bindSym(lib, out.descCreate, "acblasLtMatmulDescCreate", &out.error) &&
              bindSym(lib, out.descDestroy, "acblasLtMatmulDescDestroy", &out.error) &&
              bindSym(lib, out.descSetAttr, "acblasLtMatmulDescSetAttribute", &out.error) &&
              bindSym(lib, out.layoutCreate, "acblasLtMatrixLayoutCreate", &out.error) &&
              bindSym(lib, out.layoutDestroy, "acblasLtMatrixLayoutDestroy", &out.error) &&
              bindSym(lib, out.prefCreate, "acblasLtMatmulPreferenceCreate", &out.error) &&
              bindSym(lib, out.prefDestroy, "acblasLtMatmulPreferenceDestroy", &out.error) &&
              bindSym(lib, out.prefSetAttr, "acblasLtMatmulPreferenceSetAttribute", &out.error) &&
              bindSym(lib, out.heuristic, "acblasLtMatmulAlgoGetHeuristic", &out.error) &&
              bindSym(lib, out.matmul, "acblasLtMatmul", &out.error);
    out.loaded = ok;
    return out;
  }();
  return a;
}

}  // namespace

struct Plan {
  acblasLtHandle_t handle = nullptr;
  acblasLtMatmulDesc_t op = nullptr;
  acblasLtMatrixLayout_t wd = nullptr, ad = nullptr, dd = nullptr;
  acblasLtMatmulPreference_t pref = nullptr;
  acblasLtMatmulHeuristicResult_t res{};
  const void* a = nullptr;
  const void* w = nullptr;
  void* acc = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 0;
  int64_t m = 0, n = 0, k = 0;
  int64_t algo = -1;
  int64_t ws_required = 0;
};

bool ensureLoaded(std::string* err) {
  Api& a = api();
  if (!a.loaded && err != nullptr) {
    *err = a.error;
  }
  return a.loaded;
}

// ZW610E, 1 MiB workspace. Only use a measured candidate when both
// identifiers match the local heuristic. The candidate index can change
// across SDKs. An unrecognized bucket always keeps the vendor default.
static int qwen3Pick(const acblasLtMatmulHeuristicResult_t* choices, int count,
                     int64_t m, int64_t n, int64_t k) {
  const auto tag = [](int family) { return (int64_t{family} << 32) | 1; };
  int base = 0, target = 0;
  if (k == 1024 && n == 4096) {
    if (m == 112 || m == 128) { base = 20; target = 15; }
    if (m == 320 || m == 384) { base = 19; target = 18; }
    if (m == 512) { base = 23; target = 18; }
  } else if (k == 1024 && n == 6144) {
    if (m >= 80 && m <= 128 && m % 16 == 0) { base = 23; target = 18; }
    if (m >= 208 && m <= 256 && m % 16 == 0) { base = 19; target = 18; }
  } else if ((k == 2048 || k == 3072) && n == 1024) {
    if (m >= 112 && m <= 256 && m % 16 == 0) {
      base = 12;
      target = m <= 128 ? 13 : (m <= 160 ? 14 : 15);
    }
    if (m >= 320 && m <= 640 && m % 64 == 0) { base = 12; target = 15; }
    if (m == 704) { base = 19; target = 18; }
    if (m == 768) { base = 23; target = 18; }
    if (m == 896) { base = 23; target = 20; }
  }
  if (!target || count < 2 || static_cast<int64_t>(choices[0].algo.data[0]) != tag(base)) return 0;
  for (int i = 1; i < count; ++i) {
    if (static_cast<int64_t>(choices[i].algo.data[0]) == tag(target)) return i;
  }
  return 0;
}

Plan* createPlan(const void* a,
                 const void* w,
                 void* acc,
                 int64_t m,
                 int64_t n,
                 int64_t k,
                 void* workspace,
                 size_t workspace_bytes,
                 int64_t pick,
                 std::string* err) {
  const Api& api_ = api();
  if (!api_.loaded) {
    *err = api_.error;
    return nullptr;
  }
  std::lock_guard<std::recursive_mutex> vendor_guard(vendorMutex());
  std::fprintf(stderr, "[acblaslt-int8] createPlan begin M=%lld N=%lld K=%lld\n",
               static_cast<long long>(m), static_cast<long long>(n),
               static_cast<long long>(k));
  Plan* p = new Plan();
  p->a = a;
  p->w = w;
  p->acc = acc;
  p->ws = workspace;
  p->ws_bytes = workspace_bytes;
  p->m = m;
  p->n = n;
  p->k = k;

  auto fail = [&](const char* what, acblasStatus_t s) {
    *err = std::string(what) + ": " + statusName(s);
    destroyPlan(p);
    return nullptr;
  };

  acblasStatus_t s = api_.create(&p->handle);
  if (s != ACBLAS_STATUS_SUCCESS) return fail("acblasLtCreate", s);
  s = api_.descCreate(&p->op, ACBLAS_COMPUTE_32I, HGGC_R_32I);
  if (s != ACBLAS_STATUS_SUCCESS) return fail("matmulDescCreate", s);
  acblasOperation_t trans = ACBLAS_OP_T;
  s = api_.descSetAttr(p->op, ACBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans));
  if (s != ACBLAS_STATUS_SUCCESS) return fail("set TRANSA", s);

  s = api_.layoutCreate(&p->wd, HGGC_R_8I, k, n, k);
  if (s == ACBLAS_STATUS_SUCCESS) s = api_.layoutCreate(&p->ad, HGGC_R_8I, k, m, k);
  if (s == ACBLAS_STATUS_SUCCESS) s = api_.layoutCreate(&p->dd, HGGC_R_32I, n, m, n);
  if (s != ACBLAS_STATUS_SUCCESS) return fail("layoutCreate", s);

  s = api_.prefCreate(&p->pref);
  if (s != ACBLAS_STATUS_SUCCESS) return fail("prefCreate", s);
  size_t want = workspace_bytes;
  s = api_.prefSetAttr(p->pref, ACBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &want, sizeof(want));
  if (s != ACBLAS_STATUS_SUCCESS) return fail("prefSetAttr", s);

  acblasLtMatmulHeuristicResult_t results[kMaxCandidates];
  int usable = 0;
  const HeuristicKey hkey{m, n, k, workspace_bytes};
  {
    std::lock_guard<std::mutex> lock(heuristicCacheMutex());
    auto it = heuristicCache().find(hkey);
    if (it != heuristicCache().end()) {
      usable = it->second.n;
      std::memcpy(results, it->second.results, sizeof(results));
    }
  }
  if (usable == 0) {
    int nres = 0;
    s = api_.heuristic(p->handle, p->op, p->wd, p->ad, p->dd, p->dd, p->pref,
                       kMaxCandidates, results, &nres);
    if (s != ACBLAS_STATUS_SUCCESS) return fail("heuristic", s);
    acblasLtMatmulHeuristicResult_t usable_results[kMaxCandidates];
    for (int i = 0; i < nres; ++i) {
      if (results[i].state == ACBLAS_STATUS_SUCCESS) {
        usable_results[usable++] = results[i];
      }
    }
    if (usable == 0) {
      *err = "no usable IMMA algo (nres=" + std::to_string(nres) + ")";
      destroyPlan(p);
      return nullptr;
    }
    std::memcpy(results, usable_results, sizeof(results));
    CachedHeuristics cached;
    cached.n = usable;
    std::memcpy(cached.results, usable_results, sizeof(cached.results));
    std::lock_guard<std::mutex> lock(heuristicCacheMutex());
    heuristicCache().emplace(hkey, cached);
    if (traceEnabled()) {
      std::fprintf(stderr,
                   "[acblaslt-int8] heuristic solved M=%lld N=%lld K=%lld usable=%d\n",
                   static_cast<long long>(m), static_cast<long long>(n),
                   static_cast<long long>(k), usable);
    }
  }
  int eff = pick < 0 ? 0 : static_cast<int>(pick);
  if (eff >= usable) {
    eff = 0;
  }
  // -2 is reserved for opt-in Qwen3 PPU prebuilt linear projections.
  if (pick == -2 && workspace_bytes == (1u << 20)) {
    eff = qwen3Pick(results, usable, m, n, k);
  }
  p->res = results[eff];
  p->algo = static_cast<int64_t>(p->res.algo.data[0]);
  p->ws_required = static_cast<int64_t>(p->res.workspaceSize);
  std::fprintf(stderr, "[acblaslt-int8] createPlan done M=%lld algo=%lld\n",
               static_cast<long long>(m), static_cast<long long>(p->algo));
  return p;
}

void destroyPlan(Plan* p) {
  if (p == nullptr) {
    return;
  }
  std::lock_guard<std::recursive_mutex> vendor_guard(vendorMutex());
  const Api& a = api();
  if (p->pref) a.prefDestroy(p->pref);
  if (p->wd) a.layoutDestroy(p->wd);
  if (p->ad) a.layoutDestroy(p->ad);
  if (p->dd) a.layoutDestroy(p->dd);
  if (p->op) a.descDestroy(p->op);
  if (p->handle) a.destroy(p->handle);
  delete p;
}

bool runGemmWith(Plan* p,
                 const void* a_ptr,
                 void* acc_ptr,
                 void* ws_ptr,
                 size_t ws_bytes,
                 void* stream,
                 std::string* err) {
  const Api& a = api();
  int32_t alpha = 1, beta = 0;
  acblasStatus_t s;
  if (traceEnabled()) {
    std::fprintf(stderr, "[acb-trace] matmul_begin plan=%p a=%p acc=%p ws=%p\n",
                 static_cast<void*>(p), a_ptr, acc_ptr, ws_ptr);
  }
  {
    // Plans are shared across threads now, so the pointer refresh must happen
    // under the same lock as the launch.
    std::lock_guard<std::recursive_mutex> vendor_guard(vendorMutex());
    p->a = a_ptr;
    p->acc = acc_ptr;
    p->ws = ws_ptr;
    p->ws_bytes = ws_bytes;
    void* wp = ws_bytes > 0 ? ws_ptr : nullptr;
    s = a.matmul(p->handle,
                 p->op,
                 &alpha,
                 p->w,
                 p->wd,
                 a_ptr,
                 p->ad,
                 &beta,
                 acc_ptr,
                 p->dd,
                 acc_ptr,
                 p->dd,
                 &p->res.algo,
                 wp,
                 ws_bytes,
                 reinterpret_cast<hggcStream_t>(stream));
  }
  if (traceEnabled()) {
    std::fprintf(stderr, "[acb-trace] matmul_ret st=%d\n", static_cast<int>(s));
  }
  if (s != ACBLAS_STATUS_SUCCESS) {
    *err = std::string("acblasLtMatmul: ") + statusName(s);
    return false;
  }
  return true;
}

bool runGemm(Plan* p, void* stream, std::string* err) {
  return runGemmWith(p, p->a, p->acc, p->ws, p->ws_bytes, stream, err);
}

bool runPlanStored(Plan* p,
                   const void* act_scale,
                   const void* w_scale,
                   void* out,
                   const void* bias,
                   bool has_bias,
                   int64_t rows,
                   void* stream,
                   std::string* err) {
  return runPlan(p, act_scale, w_scale, out, bias, has_bias, rows, p->a, p->acc,
                 p->ws, p->ws_bytes, stream, err);
}

bool runPlan(Plan* p,
             const void* act_scale,
             const void* w_scale,
             void* out,
             const void* bias,
             bool has_bias,
             int64_t rows,
             const void* a_ptr,
             void* acc_ptr,
             void* ws_ptr,
             size_t ws_bytes,
             void* stream,
             std::string* err) {
  if (!runGemmWith(p, a_ptr, acc_ptr, ws_ptr, ws_bytes, stream, err)) {
    return false;
  }
  if (traceEnabled()) {
    std::fprintf(stderr, "[acb-trace] dequant_launch rows=%lld n=%lld\n",
                 static_cast<long long>(rows), static_cast<long long>(p->n));
  }
  invokeAcblasltInt8Dequant(reinterpret_cast<const int32_t*>(p->acc),
                            reinterpret_cast<const float*>(act_scale),
                            reinterpret_cast<const float*>(w_scale),
                            bias,
                            out,
                            static_cast<int>(rows),
                            static_cast<int>(p->n),
                            has_bias,
                            reinterpret_cast<cudaStream_t>(stream));
  if (traceEnabled()) {
    std::fprintf(stderr, "[acb-trace] dequant_ret\n");
  }
  return true;
}

int64_t planAlgo(const Plan* p) {
  return p->algo;
}

int64_t planWorkspaceRequired(const Plan* p) {
  return p->ws_required;
}

}  // namespace acblaslt
}  // namespace rtp_llm
#endif

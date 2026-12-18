"""Branch-local acblasLt INT8 GEMM backend for PPU W8A8 linear.

This is the B2a+B5 experiment: keep the existing quantisation entry points and
replace only the DeepGEMM call with vendor acblasLt IMMA plus a dequantisation
epilogue. Everything lives in this branch file; the migrated linear/quant files
are untouched, and the DeepGEMM path remains the default backend.
"""

import atexit
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_dense_silu_mul_int8_quant import (
    silu_mul_per_token_quant_int8_dense_from_acc,
)
from rtp_llm.models_py.kernels.ppu.int8_kernel.fused_rmsnorm_int8_quant import (
    rmsnorm_per_token_quant_int8_dense,
)

from .int8_custom_linear_base import (
    PpuInt8CustomFastLinearBase,
    _per_token_quant_int8_2d,
)

logger = logging.getLogger(__name__)

_diag_fp = None
_diag_lock = threading.Lock()
_diag_states = set()
_warmed_shapes = set()
_selftest_shapes = set()
# pybind11 objects must never be destroyed by threading.local / thread-state
# teardown (no GIL): keep them in plain dicts and clear them under GIL at exit.
_state_dicts = []
_state_dicts_lock = threading.Lock()


def _register_state_dict(d):
    with _state_dicts_lock:
        _state_dicts.append(d)


@atexit.register
def _clear_gemm_states():
    with _state_dicts_lock:
        dicts = list(_state_dicts)
        _state_dicts.clear()
    for d in dicts:
        d.clear()


def _diag(msg: str) -> None:
    """Append to a fixed, mounted log file so crash evidence survives restarts.

    The engine rotates ``stdout/stderr`` per process, but ``logs/`` (LOG_DIR)
    lives on the hippo worker volume, so a fixed name stays retrievable.
    """
    global _diag_fp
    try:
        with _diag_lock:
            if _diag_fp is None:
                base = os.environ.get("LOG_DIR") or os.path.join(os.getcwd(), "logs")
                os.makedirs(base, exist_ok=True)
                _diag_fp = open(os.path.join(base, "acblas_diag.log"), "a", buffering=1)
                try:
                    import faulthandler

                    faulthandler.enable(file=_diag_fp, all_threads=True)
                except Exception:
                    pass
            _diag_fp.write(
                f"[{time.strftime('%H:%M:%S')}][pid={os.getpid()}] "
                f"[thr={threading.get_ident()}] {msg}\n"
            )
            _diag_fp.flush()
    except Exception:
        pass


def _diag_stream() -> str:
    try:
        s = torch.cuda.current_stream()
        return f"dev={s.device} stream={s.cuda_stream}"
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"stream_error={exc!r}"

_SDK_INCLUDE = ["/usr/local/PPU_SDK/include", "/usr/local/PPU_SDK/CUDA_SDK/include"]
_PREBUILT = None
_PREBUILT_CHECKED = False
_PREBUILT_LOCK = threading.Lock()


def _load_prebuilt():
    """Return the in-repo pybind op class, or None.

    Prefer the precompiled ``librtp_compute_ops`` op: it fuses GEMM+dequant into
    one host call and needs no runtime cpp_extension compile. Set
    PPU_INT8_ACBLASLT_PREBUILT=0 to force the JIT extension for comparison.
    """
    global _PREBUILT, _PREBUILT_CHECKED
    if _PREBUILT_CHECKED:
        return _PREBUILT
    with _PREBUILT_LOCK:
        if _PREBUILT_CHECKED:
            return _PREBUILT
        _PREBUILT_CHECKED = True
        if os.environ.get("PPU_INT8_ACBLASLT_PREBUILT", "1") == "0":
            _diag("prebuilt op disabled by env")
            return None
        try:
            from librtp_compute_ops.rtp_llm_ops import (
                AcblasLtInt8Gemm as _PrebuiltGemm,
            )

            _PREBUILT = _PrebuiltGemm
            _diag("prebuilt librtp_compute_ops AcblasLtInt8Gemm available")
        except Exception:
            _diag(f"prebuilt op unavailable: {traceback.format_exc()}")
    return _PREBUILT


_SDK_LDFLAGS = [
    "-L/usr/local/PPU_SDK/lib",
    "-lacblasLt",
    "-lacblas",
    "-static-libstdc++",
    "-static-libgcc",
    "-Wl,-rpath,/usr/local/PPU_SDK/lib",
]
_WORKSPACE_BYTES = 1 << 20
# Keep in sync with scratchMaxRows() in AcblasLtInt8GemmOp.cc. Only allow
# pre-sized buckets: a larger limit also grows the per-thread scratch budget.
# Read at import, before any linear caches or decoder plans are constructed.
_MAX_ROWS = {"3072": 3072, "4096": 4096}.get(
    os.environ.get("PPU_INT8_ACBLASLT_MAX_ROWS", ""), 2048
)
# Keep the decoder and quantization dispatch unchanged. Only the prebuilt
# BF16-output GEMM can allocate its own temporary accumulator beyond this cap.
_SINGLE_GEMM_1024 = os.environ.get("PPU_INT8_SINGLE_GEMM_1024") == "1"
# Use the library's top heuristic candidate. The 4th candidate was slightly
# faster in microbenchmarks but selects different algos at some M and was not
# stable on the pod driver.
_ALGO_PICK = 0
_QWEN3_ZW610E = os.getenv("PPU_INT8_QWEN3_ZW610E_GEMM") == "1"
# pybind's torch::Tensor caster rejects Python None, so "no bias" is an
# undefined-in-effect (0-element) tensor; the op treats numel()==0 as absent.
_NO_BIAS = torch.Tensor()
_DEQUANT_BLOCK = 256
_DEQUANT_WARPS = 4

_ABL8_CORE_SRC = r"""
#include <acblasLt.h>
#include <hggc_library_types.h>

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <new>

namespace {

std::mutex& vendor_mutex() {
  static std::mutex mu;
  return mu;
}

struct State {
  acblasLtHandle_t handle = nullptr;
  acblasLtMatmulDesc_t op = nullptr;
  acblasLtMatrixLayout_t Wd = nullptr, Ad = nullptr, Dd = nullptr;
  acblasLtMatmulPreference_t pref = nullptr;
  acblasLtMatmulHeuristicResult_t res{};
  void *W = nullptr, *A = nullptr, *D = nullptr, *ws = nullptr;
  size_t ws_bytes = 0;
};

const char* st_name(acblasStatus_t s) {
  switch (s) {
    case ACBLAS_STATUS_SUCCESS: return "SUCCESS";
    case ACBLAS_STATUS_NOT_SUPPORTED: return "NOT_SUPPORTED";
    case ACBLAS_STATUS_INVALID_VALUE: return "INVALID_VALUE";
    case ACBLAS_STATUS_ALLOC_FAILED: return "ALLOC_FAILED";
    default: return "OTHER";
  }
}

bool fail(int* status, char* err, int errlen, acblasStatus_t s, const char* what) {
  *status = static_cast<int>(s);
  if (err && errlen > 0) snprintf(err, static_cast<size_t>(errlen), "%s: %s", what, st_name(s));
  return false;
}

}  // namespace

extern "C" {

void* abl8_create(void* W, void* A, void* D, void* ws, size_t ws_bytes,
                  int64_t M, int64_t N, int64_t K, int pick,
                  int64_t* algo_id, int64_t* ws_required, int* n_candidates,
                  int* status, char* err, int errlen) {
  auto* st = new (std::nothrow) State();
  if (!st) { *status = -1; return nullptr; }
  std::lock_guard<std::mutex> vendor_guard(vendor_mutex());
  st->W = W; st->A = A; st->D = D; st->ws = ws; st->ws_bytes = ws_bytes;

  acblasStatus_t s = acblasLtCreate(&st->handle);
  if (s != ACBLAS_STATUS_SUCCESS) { fail(status, err, errlen, s, "acblasLtCreate"); return nullptr; }
  s = acblasLtMatmulDescCreate(&st->op, ACBLAS_COMPUTE_32I, HGGC_R_32I);
  if (s != ACBLAS_STATUS_SUCCESS) { fail(status, err, errlen, s, "matmulDescCreate"); return nullptr; }
  acblasOperation_t tr = ACBLAS_OP_T;
  s = acblasLtMatmulDescSetAttribute(st->op, ACBLASLT_MATMUL_DESC_TRANSA, &tr, sizeof(tr));
  if (s != ACBLAS_STATUS_SUCCESS) { fail(status, err, errlen, s, "set TRANSA"); return nullptr; }

  s = acblasLtMatrixLayoutCreate(&st->Wd, HGGC_R_8I, K, N, K);
  if (s == ACBLAS_STATUS_SUCCESS) s = acblasLtMatrixLayoutCreate(&st->Ad, HGGC_R_8I, K, M, K);
  if (s == ACBLAS_STATUS_SUCCESS) s = acblasLtMatrixLayoutCreate(&st->Dd, HGGC_R_32I, N, M, N);
  if (s != ACBLAS_STATUS_SUCCESS) { fail(status, err, errlen, s, "layoutCreate"); return nullptr; }

  s = acblasLtMatmulPreferenceCreate(&st->pref);
  if (s != ACBLAS_STATUS_SUCCESS) { fail(status, err, errlen, s, "prefCreate"); return nullptr; }
  size_t want = ws_bytes;
  s = acblasLtMatmulPreferenceSetAttribute(
      st->pref, ACBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &want, sizeof(want));
  if (s != ACBLAS_STATUS_SUCCESS) { fail(status, err, errlen, s, "prefSetAttr"); return nullptr; }

  acblasLtMatmulHeuristicResult_t results[8];
  int nres = 0;
  s = acblasLtMatmulAlgoGetHeuristic(st->handle, st->op, st->Wd, st->Ad, st->Dd,
                                     st->Dd, st->pref, 8, results, &nres);
  if (s != ACBLAS_STATUS_SUCCESS) { fail(status, err, errlen, s, "heuristic"); return nullptr; }
  int usable = 0, chosen = -1;
  int idx[8];
  for (int i = 0; i < nres; ++i) {
    if (results[i].state == ACBLAS_STATUS_SUCCESS) idx[usable++] = i;
  }
  if (n_candidates) *n_candidates = usable;
  if (usable > 0) {
    int eff = pick < 0 ? 0 : pick;
    chosen = idx[eff < usable ? eff : 0];  // tuned pick, fall back to the first
    st->res = results[chosen];
  }
  if (chosen < 0) {
    *status = static_cast<int>(ACBLAS_STATUS_NOT_SUPPORTED);
    if (err && errlen > 0)
      snprintf(err, static_cast<size_t>(errlen), "no usable IMMA algo (nres=%d, usable=%d)", nres, usable);
    return nullptr;
  }
  *algo_id = static_cast<int64_t>(st->res.algo.data[0]);
  *ws_required = static_cast<int64_t>(st->res.workspaceSize);
  *status = 0;
  return st;
}

int abl8_run(void* h, void* stream) {
  auto* st = static_cast<State*>(h);
  hggcStream_t s = reinterpret_cast<hggcStream_t>(stream);
  std::lock_guard<std::mutex> vendor_guard(vendor_mutex());
  void* wp = st->ws_bytes > 0 ? st->ws : nullptr;
  int32_t alpha = 1, beta = 0;
  return static_cast<int>(acblasLtMatmul(
      st->handle, st->op, &alpha, st->W, st->Wd, st->A, st->Ad, &beta,
      st->D, st->Dd, st->D, st->Dd, &st->res.algo, wp, st->ws_bytes, s));
}

void abl8_destroy(void* h) {
  auto* st = static_cast<State*>(h);
  if (!st) return;
  std::lock_guard<std::mutex> vendor_guard(vendor_mutex());
  if (st->pref) acblasLtMatmulPreferenceDestroy(st->pref);
  if (st->Wd) acblasLtMatrixLayoutDestroy(st->Wd);
  if (st->Ad) acblasLtMatrixLayoutDestroy(st->Ad);
  if (st->Dd) acblasLtMatrixLayoutDestroy(st->Dd);
  if (st->op) acblasLtMatmulDescDestroy(st->op);
  if (st->handle) acblasLtDestroy(st->handle);
  delete st;
}

}  // extern "C"
"""

_ABL8_BIND_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cstdint>
#include <stdexcept>
#include <string>

extern "C" {
void* abl8_create(void* W, void* A, void* D, void* ws, size_t ws_bytes,
                  int64_t M, int64_t N, int64_t K, int pick,
                  int64_t* algo_id, int64_t* ws_required, int* n_candidates,
                  int* status, char* err, int errlen);
int abl8_run(void* h, void* stream);
void abl8_destroy(void* h);
}

namespace {

struct Int8Gemm {
  void* h = nullptr;
  torch::Tensor A, W, D, ws;
  int64_t algo_id = -1, ws_required = 0;
  int64_t candidates = 0;

  Int8Gemm(torch::Tensor A_, torch::Tensor W_, torch::Tensor D_, torch::Tensor ws_,
           int64_t pick)
      : A(std::move(A_)), W(std::move(W_)), D(std::move(D_)), ws(std::move(ws_)) {
    TORCH_CHECK(A.is_cuda() && W.is_cuda() && D.is_cuda() && ws.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(A.scalar_type() == at::kChar && W.scalar_type() == at::kChar, "A/W must be int8");
    TORCH_CHECK(D.scalar_type() == at::kInt, "D must be int32");
    TORCH_CHECK(A.dim() == 2 && W.dim() == 2 && D.dim() == 2, "2D required");
    int64_t M = A.size(0), K = A.size(1), N = W.size(0);
    TORCH_CHECK(W.size(1) == K && D.size(0) == M && D.size(1) == N, "shape mismatch");
    TORCH_CHECK(A.is_contiguous() && W.is_contiguous() && D.is_contiguous(), "contiguous required");
    char err[256] = {0};
    int status = 0;
    int ncand = 0;
    h = abl8_create(W.data_ptr(), A.data_ptr(), D.data_ptr(), ws.data_ptr(),
                    static_cast<size_t>(ws.numel()), M, N, K,
                    static_cast<int>(pick),
                    &algo_id, &ws_required, &ncand, &status, err, sizeof(err));
    candidates = ncand;
    TORCH_CHECK(h != nullptr, "abl8_create failed: ", err, " status=", status);
  }

  ~Int8Gemm() { if (h) abl8_destroy(h); }

  void run() {
    void* stream = reinterpret_cast<void*>(at::cuda::getCurrentCUDAStream(A.get_device()).stream());
    int rc = abl8_run(h, stream);
    TORCH_CHECK(rc == 0, "acblasLtMatmul failed rc=", rc);
  }
  int64_t algo() const { return algo_id; }
  int64_t workspace_required() const { return ws_required; }
  int64_t num_candidates() const { return candidates; }
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<Int8Gemm>(m, "Int8Gemm")
      .def(py::init<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t>(),
           py::arg("A"), py::arg("W"), py::arg("D"), py::arg("ws"), py::arg("pick") = -1)
      .def("run", &Int8Gemm::run, py::call_guard<py::gil_scoped_release>())
      .def("algo", &Int8Gemm::algo)
      .def("workspace_required", &Int8Gemm::workspace_required)
      .def("num_candidates", &Int8Gemm::num_candidates);
}
"""

_ext = None
_ext_error = None
_ext_lock = threading.Lock()
_warm_failed_logged = False
_inflight = {}
_inflight_lock = threading.Lock()
_watchdog_started = False


def _set_inflight(label: str, rows: int) -> None:
    # Plain dict writes are atomic under the GIL; taking a lock here ran on the
    # hot path of every fused op call for no safety gain.
    _inflight[threading.get_ident()] = (label, rows, time.time())


def _clear_inflight() -> None:
    _inflight.pop(threading.get_ident(), None)


def _ensure_watchdog() -> None:
    global _watchdog_started
    if _watchdog_started:
        return
    with _inflight_lock:
        if _watchdog_started:
            return
        _watchdog_started = True

    def _watch():
        while True:
            time.sleep(5.0)
            now = time.time()
            stuck = [
                (tid, lbl, rows, now - t0)
                for tid, (lbl, rows, t0) in list(_inflight.items())
                if now - t0 > 15.0
            ]
            if not stuck:
                continue
            for tid, lbl, rows, age in stuck:
                _diag(f"WATCHDOG thread={tid} stuck {age:.1f}s in {lbl} rows={rows}")

    threading.Thread(target=_watch, name="acblas-watchdog", daemon=True).start()


def _load_ext():
    global _ext, _ext_error
    if _ext is not None:
        return _ext
    with _ext_lock:
        if _ext is not None:
            return _ext
        if _ext_error is not None:
            raise _ext_error
        from torch.utils.cpp_extension import load

        src_dir = Path(tempfile.gettempdir()) / "rtp_ppu_acblaslt_int8"
        src_dir.mkdir(parents=True, exist_ok=True)
        core = src_dir / "abl8_core.cpp"
        bind = src_dir / "abl8_bind.cpp"
        core.write_text(_ABL8_CORE_SRC)
        bind.write_text(_ABL8_BIND_SRC)
        _diag(
            f"load_ext begin torch={torch.__version__} exe={sys.executable} "
            f"cwd={os.getcwd()} {_diag_stream()} LD_LIBRARY_PATH="
            f"{os.environ.get('LD_LIBRARY_PATH', '')[:400]}"
        )
        t0 = time.time()
        try:
            _ext = load(
                name="rtp_ppu_acblaslt_int8_ext",
                sources=[str(core), str(bind)],
                extra_include_paths=_SDK_INCLUDE,
                extra_cflags=["-O2"],
                extra_ldflags=_SDK_LDFLAGS,
                verbose=False,
            )
        except Exception as exc:  # latch: never retry a 1-minute build
            _ext_error = exc
            _diag(f"load_ext FAILED after {time.time() - t0:.1f}s: {traceback.format_exc()}")
            raise
        _diag(f"load_ext OK in {time.time() - t0:.1f}s file={getattr(_ext, '__file__', '?')}")
        try:
            so = getattr(_ext, "__file__", "")
            ldd = subprocess.run(["ldd", so], capture_output=True, text=True, timeout=20)
            _diag("ldd:\n" + (ldd.stdout or ldd.stderr or "")[:2000])
        except Exception:
            _diag("ldd failed: " + traceback.format_exc())
        return _ext


# Per-thread buffers keyed by thread id. threading.local is unusable here:
# the engine destroys it on C++ threads without the GIL, which crashes torch's
# pyobject decref (tstate_delete_common).
_thread_ws_local = threading.local()
_workspaces = {}
_workspace_lock = threading.Lock()

# Bounded pad-sized quant scratch: one `_MAX_ROWS`-row buffer per
# (thread, device, K). Reusing it removes two allocations and two slices per
# linear call while the thread cap keeps extra device memory flat (~8 MiB).
_PADDED_QUANT = {}
_PADDED_QUANT_LOCK = threading.Lock()
_PADDED_QUANT_MAX_THREADS = 2


def _thread_workspace(device: torch.device) -> torch.Tensor:
    """Per-thread vendor scratch.

    Concurrent GEMMs share the same device but not the same scratch: the
    vendor kernel writes the workspace while the launch is in flight, so one
    buffer per thread is required for correctness.
    """
    cache = getattr(_thread_ws_local, "by_device", None)
    if cache is None:
        cache = {}
        _thread_ws_local.by_device = cache
    key = device.index if device.index is not None else -1
    ws = cache.get(key)
    if ws is None:
        ws = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        cache[key] = ws
    return ws


def _shared_workspace(device: torch.device) -> torch.Tensor:
    ws = _workspaces.get(device)
    if ws is not None:
        return ws
    with _workspace_lock:
        ws = _workspaces.get(device)
        if ws is None:
            ws = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
            _workspaces[device] = ws
    return ws


def _pad_rows(rows: int) -> int:
    """Round M up so nearby prompt lengths share one acblasLt state.

    A new shape costs 60-90 us per linear, and above ~1536 rows each bucket
    also retains ~40MB of vendor workspace, so the buckets coarsen as M grows:
    8/16/64/128/256-row steps. Extra GEMM rows cost ~0.06 us per row, orders of
    magnitude below the host-side plan burst they avoid.
    """
    if rows <= 64:
        return (rows + 7) // 8 * 8
    if rows <= 256:
        return (rows + 15) // 16 * 16
    if rows <= 1024:
        return (rows + 63) // 64 * 64
    if rows <= 1536:
        return (rows + 127) // 128 * 128
    return (rows + 255) // 256 * 256


def _can_extend(t: torch.Tensor, rows: int) -> bool:
    """True when ``t`` is an offset-0 view of a buffer that has ``rows`` rows."""
    try:
        need = rows * t.shape[-1] * t.element_size()
        return t.storage_offset() == 0 and t.untyped_storage().nbytes() >= need
    except Exception:
        return False


def _acc_scratch(rows: int, width: int, device: torch.device):
    """int32 accumulator, allocated per call.

    Caching by (thread, rows) blows up device memory with the engine thread
    pool and row buckets; torch's allocator already reuses freed blocks.
    """
    if rows > _MAX_ROWS:
        return None
    return torch.empty((rows, width), dtype=torch.int32, device=device)


@triton.jit
def _dequant_kernel(
    acc_ptr,
    qs_ptr,
    ws_ptr,
    bias_ptr,
    out_ptr,
    n_cols,
    BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    OUT_FP16: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    acc = tl.load(acc_ptr + row * n_cols + cols, mask=mask, other=0).to(tl.float32)
    qs = tl.load(qs_ptr + row)
    ws = tl.load(ws_ptr + cols, mask=mask, other=0.0)
    val = acc * qs * ws
    if HAS_BIAS:
        val += tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if OUT_FP16:
        tl.store(out_ptr + row * n_cols + cols, val.to(tl.float16), mask=mask)
    else:
        tl.store(out_ptr + row * n_cols + cols, val.to(tl.bfloat16), mask=mask)


@triton.jit
def _dequant_add_kernel(
    acc_ptr,
    qs_ptr,
    ws_ptr,
    bias_ptr,
    res_ptr,
    out_ptr,
    n_cols,
    BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """out = bf16(residual + bf16(acc * qs * ws + bias)).

    The inner bf16 rounding keeps this bit-compatible with "dequant, then add"
    (dequant emits bf16, the residual add is done in fp32 and rounded once).
    """
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    acc = tl.load(acc_ptr + row * n_cols + cols, mask=mask, other=0).to(tl.float32)
    qs = tl.load(qs_ptr + row)
    ws = tl.load(ws_ptr + cols, mask=mask, other=0.0)
    val = acc * qs * ws
    if HAS_BIAS:
        val += tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dq = val.to(tl.bfloat16).to(tl.float32)
    res = tl.load(res_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * n_cols + cols, (res + dq).to(tl.bfloat16), mask=mask)


def _dequant(acc, q_scale, w_scale, out, bias=None, block=None, warps=None):
    rows, n = acc.shape
    block = _DEQUANT_BLOCK if block is None else block
    warps = _DEQUANT_WARPS if warps is None else warps
    grid = (rows, triton.cdiv(n, block))
    _dequant_kernel[grid](
        acc,
        q_scale,
        w_scale,
        bias if bias is not None else acc,
        out,
        n_cols=n,
        BLOCK=block,
        HAS_BIAS=bias is not None,
        OUT_FP16=out.dtype == torch.float16,
        num_warps=warps,
        num_stages=1,
    )
    return out


_warm_guard_lock = threading.Lock()


def _warm_guard():
    return _warm_guard_lock


def _qkv_probe_cpu():
    """Independent reference for the consistent prefill QKV startup check.

    Match the 256-lane reduction and BF16 boundary of rmsnorm_quant_kernel.
    Triton's approximate divide can cross a half-integer before rounding.
    Comparing those two quantizers on a random probe can silently change
    the selected projection path across worker restarts.
    """
    rng = torch.Generator(device="cpu").manual_seed(0)
    x = (torch.randn((8, 1024), generator=rng, device="cpu") * 0.5).bfloat16()
    gamma = (torch.randn(1024, generator=rng, device="cpu") * 0.1 + 1).bfloat16()
    parts = x.float().square().split(256, dim=1)
    ss = parts[0] + parts[1] + parts[2] + parts[3]
    while ss.shape[1] > 1:
        left, right = ss.chunk(2, dim=1)
        ss = left + right
    inv = torch.rsqrt(ss / 1024 + 1e-6)
    y = (x.float() * inv * gamma.float()).bfloat16().float()
    peak = y.abs().amax(dim=1, keepdim=True).clamp_min(1e-10)
    scaled = y / peak * 127.0
    # roundf: halfway cases go away from zero, not to even.
    mag = scaled.abs()
    whole = mag.floor()
    q = scaled.sign() * (whole + (mag - whole >= 0.5))
    return x, gamma, q.to(torch.int8), peak / 127.0


class PpuInt8AcblasLtLinearFast(PpuInt8CustomFastLinearBase):
    """acblasLt IMMA GEMM + dequant epilogue; never runs DeepGEMM."""

    # int32-accumulator entry points need a resident acc row budget; above it
    # the decoder uses the quant/SiLU path, which chunks inside acb.
    max_int32_rows = _MAX_ROWS
    # Opt in only for the Qwen3 TP=1 fused decoder. A row budget must not
    # implicitly choose a different quantizer for the very same token.
    consistent_prefill = os.environ.get("PPU_INT8_CONSISTENT_PREFILL") == "1"
    supports_mlp_tail = True
    supports_attn_block = True

    def _maybe_warmup(self) -> None:
        # Isolation: the DeepGEMM backend's warmup must not run in acb mode.
        _diag(f"skip deepgemm warmup n={self.n} k={self.k}")

    def _quant_buffers(self, rows, width, device):
        """Pad-sized quant scratch, reused per (thread, device, K).

        The buffer has ``_MAX_ROWS`` rows so the C++ op can keep its plan cache
        keyed on padded M while only real rows are written/read. Reuse is safe
        because a thread runs one forward at a time and the quant kernel and
        GEMM are issued on the same stream; the 2-thread cap bounds the extra
        device memory (~8 MiB total).
        """
        if rows <= 0:
            return None, None
        if rows > _MAX_ROWS:
            q = torch.empty((rows, width), dtype=torch.int8, device=device)
            s = torch.empty((rows, 1), dtype=torch.float32, device=device)
            return q, s
        key = (threading.get_ident(), str(device), width)
        buf = _PADDED_QUANT.get(key)
        if buf is None:
            with _PADDED_QUANT_LOCK:
                buf = _PADDED_QUANT.get(key)
                if buf is None:
                    threads = {k[0] for k in _PADDED_QUANT}
                    if len(threads) >= _PADDED_QUANT_MAX_THREADS:
                        q = torch.empty((_MAX_ROWS, width), dtype=torch.int8, device=device)
                        s = torch.empty((_MAX_ROWS, 1), dtype=torch.float32, device=device)
                        return q[:rows], s[:rows]
                    buf = (
                        torch.empty((_MAX_ROWS, width), dtype=torch.int8, device=device),
                        torch.empty((_MAX_ROWS, 1), dtype=torch.float32, device=device),
                    )
                    _PADDED_QUANT[key] = buf
        q, s = buf
        return q[:rows], s[:rows]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._acblas_states = {}
        _register_state_dict(self._acblas_states)
        # Replaced legacy states retire here instead of being dropped: the
        # vendor handle teardown must not run while the stream still references
        # an earlier launch of the same shape.
        self._acblas_retired = []
        self._acblas_disabled = False
        # Single-call path: one C++ object per layer caches plans per (thread, M)
        # and pads/allocates internally, so Python only passes tensors.
        self._fast_linear = None
        # C++-allocated accumulator entry points; disabled automatically if the
        # prebuilt library predates them, so the proven run_fast path takes over.
        self._alloc_op = False
        self._rmsnorm_op = False
        self._rmsnorm_int32_op = False
        self._mlp_tail_op = False
        # Preformatted watchdog labels: the hot path must not build strings per call.
        self._inflight_fast = f"fast gemm n={self.n} k={self.k}"
        self._inflight_fused = f"fused gemm n={self.n} k={self.k}"
        self._inflight_gemm = f"gemm n={self.n} k={self.k}"
        self._inflight_rmsnorm = f"rmsnorm_quant k={self.k}"
        self._inflight_silu = f"silu_from_acc k={self.k}"
        # Compile during model load, never on the first request: a ~40 s JIT
        # build inside a request can trip the worker watchdog.
        global _warm_failed_logged
        _diag(
            f"init linear n={self.n} k={self.k} {_diag_stream()} "
            f"env_backend={os.environ.get('PPU_INT8_GEMM_BACKEND')}"
        )
        _ensure_watchdog()
        try:
            if _load_prebuilt() is None:
                _load_ext()
        except Exception:
            self._acblas_disabled = True
            if not _warm_failed_logged:
                _warm_failed_logged = True
                logger.exception(
                    "acblasLt INT8 extension unavailable; using DeepGEMM"
                )
        self._selftest()
        try:
            prebuilt = _load_prebuilt()
            if prebuilt is not None and not self._acblas_disabled:
                self._fast_linear = prebuilt(
                    self.weight,
                    _shared_workspace(self.weight.device),
                    -2 if _QWEN3_ZW610E and self.consistent_prefill else _ALGO_PICK,
                )
                self._alloc_op = True
                _diag(f"fast linear ready n={self.n} k={self.k}")
        except Exception:
            _diag(f"fast linear init FAILED n={self.n}: {traceback.format_exc()}")
        self._warm_production_shapes()
        self._selftest_bf16_op()
        self._selftest_fused_ops()

    def _selftest_bf16_op(self) -> None:
        """Compare the fused quant+GEMM+dequant op with the existing path.

        Runs once per layer at load time; disables the new entry point on any
        mismatch or failure so a bad kernel never reaches a request.
        """
        self._bf16_op = False
        fast = self._fast_linear
        if fast is None or self._acblas_disabled:
            return
        if os.environ.get("PPU_ACB_BF16_OP", "1") == "0":
            _diag(f"bf16 op disabled by env n={self.n} k={self.k}")
            return
        try:
            dev = self.weight.device
            x = torch.randn((8, self.k), dtype=torch.bfloat16, device=dev) * 0.5
            ref = self._forward_one(
                *self._quantize_2d(x, True), output_dtype=torch.bfloat16
            )
            got = fast.forward_bf16(
                x, self.weight_scale, _NO_BIAS, _thread_workspace(dev)
            )
            diff = (got.float() - ref.float()).abs().max().item()
            self._bf16_op = diff <= 0.05
            _diag(
                f"bf16 op selftest n={self.n} k={self.k} maxdiff={diff:.6f} "
                f"enabled={self._bf16_op}"
            )
        except Exception:
            self._bf16_op = False
            _diag(f"bf16 op selftest FAILED n={self.n} k={self.k}: {traceback.format_exc()}")

    def _selftest_fused_ops(self) -> None:
        """Validate the rmsnorm / MLP-tail entries against the Python paths."""
        fast = self._fast_linear
        if fast is None or self._acblas_disabled:
            return
        if os.environ.get("PPU_ACB_FUSED_OPS", "1") == "0":
            _diag(f"fused ops disabled by env n={self.n} k={self.k}")
            return
        dev = self.weight.device
        try:
            rows = 8
            fixed_probe = self.consistent_prefill and (self.k, self.n) == (1024, 4096) and self.bias is None
            if fixed_probe:
                x, gamma, q, scale = (v.to(dev) for v in _qkv_probe_cpu())
                ref = self.forward_quantized(q, scale, output_dtype=x.dtype)
            else:
                x = torch.randn((rows, self.k), dtype=torch.bfloat16, device=dev) * 0.5
                gamma = torch.randn(self.k, dtype=torch.bfloat16, device=dev) * 0.1 + 1.0
                ref = super().forward_rmsnorm_quantized(x, gamma, 1e-6)
            got = fast.forward_rmsnorm_bf16(
                x, gamma, 1e-6, self.weight_scale, _NO_BIAS,
                _thread_workspace(dev),
            )
            diff = (got.float() - ref.float()).abs().max().item()
            self._rmsnorm_op = diff <= 0.05
            _diag(
                f"rmsnorm op selftest n={self.n} k={self.k} fixed_probe={fixed_probe} maxdiff={diff:.6f} "
                f"enabled={self._rmsnorm_op}"
            )
            if fixed_probe and not self._rmsnorm_op:
                logger.warning("Consistent QKV RMSNorm selftest failed (maxdiff=%s)", diff)
        except Exception:
            self._rmsnorm_op = False
            _diag(f"rmsnorm op selftest FAILED n={self.n} k={self.k}: {traceback.format_exc()}")
            if self.consistent_prefill and (self.k, self.n) == (1024, 4096):
                logger.exception("Consistent QKV RMSNorm selftest raised an exception")
        try:
            rows = 8
            x = torch.randn((rows, self.k), dtype=torch.bfloat16, device=dev) * 0.5
            gamma = (torch.randn(self.k, dtype=torch.bfloat16, device=dev) * 0.1 + 1.0)
            ref_acc, ref_s, ref_rows = self._forward_rmsnorm_quantized_int32_impl(
                x, gamma, 1e-6
            )
            acc, act_s, got_rows = fast.forward_rmsnorm_int32(
                x, gamma, 1e-6, _thread_workspace(dev)
            )
            # Only the int8 quantiser differs (tie rounding): compare the
            # decoded values, not the raw int32 accumulators.
            ws = self.weight_scale.reshape(-1)
            a = acc[:got_rows].float() * act_s[:got_rows] * ws
            b = ref_acc[:ref_rows].float() * ref_s[:ref_rows] * ws
            diff = (a - b).abs().max().item()
            self._rmsnorm_int32_op = got_rows == ref_rows and diff <= 0.05
            _diag(
                f"rmsnorm int32 op selftest n={self.n} k={self.k} "
                f"maxdiff={diff:.6f} enabled={self._rmsnorm_int32_op}"
            )
        except Exception:
            self._rmsnorm_int32_op = False
            _diag(
                f"rmsnorm int32 op selftest FAILED n={self.n} k={self.k}: "
                f"{traceback.format_exc()}"
            )
        try:
            rows = 8
            acc = torch.randint(
                -2048, 2048, (rows, 2 * self.k), dtype=torch.int32, device=dev
            )
            act_scale = torch.rand((rows, 1), device=dev) * 0.002 + 1e-4
            up_w_scale = torch.rand((2 * self.k,), device=dev) * 0.002 + 1e-4
            up_bias = torch.randn((2 * self.k,), dtype=torch.bfloat16, device=dev) * 0.1
            residual = torch.randn((rows, self.n), dtype=torch.bfloat16, device=dev) * 0.5
            q, s = self.silu_and_mul_quant_int32_from_acc(
                acc, act_scale, up_w_scale, up_bias, rows=rows
            )
            dacc, _, drows = self.forward_prequantized_int32(q, s)
            ref = self.dequant_add(
                dacc, s, self.weight_scale, residual, self.bias, rows=drows
            )
            got = fast.mlp_tail(
                acc, act_scale, up_w_scale, up_bias, residual,
                self.weight_scale,
                self.bias if self.bias is not None else _NO_BIAS,
                rows, _thread_workspace(dev),
            )
            diff = (got.float() - ref.float()).abs().max().item()
            self._mlp_tail_op = diff <= 0.05
            _diag(
                f"mlp tail op selftest n={self.n} k={self.k} maxdiff={diff:.6f} "
                f"enabled={self._mlp_tail_op}"
            )
        except Exception:
            self._mlp_tail_op = False
            _diag(
                f"mlp tail op selftest FAILED n={self.n} k={self.k}: "
                f"{traceback.format_exc()}"
            )

    def forward_rmsnorm_quantized(self, x, weight, eps):
        fast = self._fast_linear
        if (
            fast is not None
            and self._rmsnorm_op
            and not self._acblas_disabled
            and isinstance(x, torch.Tensor)
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.shape[-1] == self.k
            and x.is_contiguous()
            and x.shape[0] <= _MAX_ROWS
            and weight is not None
            and weight.dtype == torch.bfloat16
            and weight.device == x.device
            and weight.shape == (self.k,)
            and weight.is_contiguous()
            and (self.bias is None or self.bias.dtype == torch.bfloat16)
        ):
            bias = self.bias if self.bias is not None else _NO_BIAS
            _set_inflight(self._inflight_rmsnorm, x.shape[0])
            try:
                out = fast.forward_rmsnorm_bf16(
                    x, weight, eps, self.weight_scale, bias,
                    _thread_workspace(x.device),
                )
                _clear_inflight()
                return out
            except Exception:
                _clear_inflight()
                self._rmsnorm_op = False
                _diag(
                    f"forward_rmsnorm_bf16 FAILED n={self.n} k={self.k}: "
                    f"{traceback.format_exc()}"
                )
        return super().forward_rmsnorm_quantized(x, weight, eps)

    def forward_rmsnorm_quantized_int32(self, x, weight, eps):
        fast = self._fast_linear
        if (
            fast is not None
            and self._rmsnorm_int32_op
            and not self._acblas_disabled
            and isinstance(x, torch.Tensor)
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.shape[-1] == self.k
            and x.is_contiguous()
            and x.shape[0] <= _MAX_ROWS
            and weight.dtype == torch.bfloat16
            and weight.device == x.device
            and weight.shape == (self.k,)
            and weight.is_contiguous()
        ):
            _set_inflight(self._inflight_rmsnorm, x.shape[0])
            try:
                state = fast.forward_rmsnorm_int32(
                    x, weight, eps, _thread_workspace(x.device)
                )
                _clear_inflight()
                return state
            except Exception:
                _clear_inflight()
                self._rmsnorm_int32_op = False
                _diag(
                    f"forward_rmsnorm_int32 FAILED n={self.n} k={self.k}: "
                    f"{traceback.format_exc()}"
                )
        return self._forward_rmsnorm_quantized_int32_impl(x, weight, eps)

    def mlp_tail(self, acc, act_scale, up_w_scale, up_bias, residual,
                 down_w_scale, down_bias, rows):
        fast = self._fast_linear
        if fast is None or not self._mlp_tail_op or self._acblas_disabled:
            raise RuntimeError("mlp_tail unavailable")
        return fast.mlp_tail(
            acc, act_scale, up_w_scale,
            up_bias if up_bias is not None else _NO_BIAS,
            residual, down_w_scale,
            down_bias if down_bias is not None else _NO_BIAS,
            rows, _thread_workspace(residual.device),
        )

    def mlp_block(self, up, x, weight, eps, up_w_scale, up_bias, residual,
                  down_w_scale, down_bias):
        fast = self._fast_linear
        up_fast = getattr(up, "_fast_linear", None)
        if fast is None or up_fast is None or self._acblas_disabled:
            raise RuntimeError("mlp_block unavailable")
        return fast.mlp_block(
            up_fast, x, weight, eps,
            up_w_scale,
            up_bias if up_bias is not None else _NO_BIAS,
            residual, down_w_scale,
            down_bias if down_bias is not None else _NO_BIAS,
            _thread_workspace(residual.device),
        )

    def mlp_block_add(self, up, residual, x, weight, eps, up_w_scale, up_bias,
                      down_w_scale, down_bias):
        fast = self._fast_linear
        up_fast = getattr(up, "_fast_linear", None)
        if fast is None or up_fast is None or self._acblas_disabled:
            raise RuntimeError("mlp_block_add unavailable")
        return fast.mlp_block_add(
            up_fast, residual, x, weight, eps,
            up_w_scale,
            up_bias if up_bias is not None else _NO_BIAS,
            down_w_scale,
            down_bias if down_bias is not None else _NO_BIAS,
            _thread_workspace(residual.device),
        )

    def qwen3_chunked_qkv(self, x, norm, cap):
        return self._fast_linear.qwen3_chunked_qkv(
            x, norm.weight, norm.variance_epsilon, self.weight_scale,
            _thread_workspace(x.device), cap,
        )

    def qwen3_chunked_block(self, o, up, x, residual, post, cap, following):
        qkv = following.self_attn.qkv_proj if following is not None else None
        norm = following.input_layernorm if following is not None else None
        return self._fast_linear.qwen3_chunked_block(
            o._fast_linear, up._fast_linear, x, o.weight_scale, residual,
            post.weight, post.variance_epsilon, up.weight_scale, self.weight_scale,
            _thread_workspace(x.device), cap, qkv._fast_linear if qkv is not None else None,
            norm.weight if norm is not None else _NO_BIAS,
            norm.variance_epsilon if norm is not None else 0.0,
            qkv.weight_scale if qkv is not None else _NO_BIAS,
        )

    def mlp_block_from_attn_next(self, o, up, x, residual, post, qkv, norm):
        return self._fast_linear.mlp_block_from_attn_next(
            o._fast_linear, up._fast_linear, x, o.weight_scale, _NO_BIAS,
            residual, post.weight, post.variance_epsilon, up.weight_scale,
            _NO_BIAS, self.weight_scale, _NO_BIAS, _thread_workspace(x.device),
            qkv._fast_linear, norm.weight, norm.variance_epsilon, qkv.weight_scale,
        )

    def mlp_block_from_attn(self, o, up, x, o_w_scale, o_bias, residual, weight,
                            eps, up_w_scale, up_bias, down_w_scale, down_bias):
        fast = self._fast_linear
        o_fast = getattr(o, "_fast_linear", None)
        up_fast = getattr(up, "_fast_linear", None)
        if fast is None or o_fast is None or up_fast is None or self._acblas_disabled:
            raise RuntimeError("mlp_block_from_attn unavailable")
        return fast.mlp_block_from_attn(
            o_fast, up_fast, x, o_w_scale,
            o_bias if o_bias is not None else _NO_BIAS,
            residual, weight, eps, up_w_scale,
            up_bias if up_bias is not None else _NO_BIAS,
            down_w_scale,
            down_bias if down_bias is not None else _NO_BIAS,
            _thread_workspace(residual.device),
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """BF16 input: one C++ call does quant + GEMM + dequant."""
        fast = self._fast_linear
        if (
            fast is not None
            and self._bf16_op
            and not self._acblas_disabled
            and input.dtype == torch.bfloat16
            and input.device == self.weight.device
            and input.shape[-1] == self.k
            and (self.bias is None or self.bias.dtype == torch.bfloat16)
        ):
            input_2d = input if input.ndim == 2 else input.reshape(-1, self.k)
            if input_2d.is_contiguous() and input_2d.shape[0] <= _MAX_ROWS:
                bias = self.bias if self.bias is not None else _NO_BIAS
                _set_inflight(self._inflight_fast, input_2d.shape[0])
                try:
                    out = fast.forward_bf16(
                        input_2d,
                        self.weight_scale,
                        bias,
                        _thread_workspace(input_2d.device),
                    )
                    _clear_inflight()
                    return (
                        out
                        if input.ndim == 2
                        else out.view(*input.shape[:-1], self.n)
                    )
                except Exception:
                    _clear_inflight()
                    self._bf16_op = False
                    _diag(
                        f"forward_bf16 FAILED n={self.n} k={self.k}: "
                        f"{traceback.format_exc()}"
                    )
        return super().forward(input)

    def _warm_production_shapes(self) -> None:
        """Trigger first-use costs at load: big-M GEMM + acb-only Triton kernels.

        The first long request otherwise JIT-compiles `_dequant` and the fused
        SiLU kernel and runs the first M=576 GEMM inside the request, which can
        look like a hang to the health watchdog.
        """
        key = (self.n, self.k)
        if key in _warmed_shapes:
            return
        with _warm_guard():
            if key in _warmed_shapes:
                return
            try:
                dev = self.weight.device
                m = 8
                acc = torch.zeros((m, self.n), dtype=torch.int32, device=dev)
                s = torch.ones((m, 1), dtype=torch.float32, device=dev)
                out = torch.empty((m, self.n), dtype=torch.bfloat16, device=dev)
                t0 = time.time()
                _dequant(acc, s, self.weight_scale, out)
                torch.cuda.synchronize(dev)
                _diag(f"warm dequant n={self.n} {time.time() - t0:.2f}s")
                t0 = time.time()
                acc2 = torch.zeros((8, 2 * self.k), dtype=torch.int32, device=dev)
                ws2 = torch.ones((2 * self.k, 1), dtype=torch.float32, device=dev)
                a_s = torch.ones((8, 1), dtype=torch.float32, device=dev)
                silu_mul_per_token_quant_int8_dense_from_acc(
                    acc2, a_s, ws2, rows=8
                )
                torch.cuda.synchronize(dev)
                _diag(f"warm silu K={self.k} {time.time() - t0:.2f}s")
                _warmed_shapes.add(key)
            except Exception:
                _diag(f"warm FAILED n={self.n} k={self.k}: {traceback.format_exc()}")

    def _selftest(self) -> None:
        """One tiny GEMM on this layer's real weight, during model load.

        Distinguishes handle/stream/thread problems from request-time issues;
        a native fault here is captured by the diag faulthandler.
        """
        if self._acblas_disabled:
            _diag(f"selftest skipped (disabled) n={self.n} k={self.k}")
            return
        if (self.n, self.k) in _selftest_shapes:
            return
        try:
            dev = self.weight.device
            q = torch.zeros((8, self.k), dtype=torch.int8, device=dev)
            acc = torch.zeros((8, self.n), dtype=torch.int32, device=dev)
            gemm = self._acblas_state(q, acc)
            self._run_gemm_only(gemm)
            torch.cuda.synchronize(dev)
            _diag(
                f"selftest OK n={self.n} k={self.k} algo={gemm.algo()} "
                f"{_diag_stream()}"
            )
            _selftest_shapes.add((self.n, self.k))
            key = (threading.get_ident(), 8, self.n, self.k)
            probe = self._acblas_states.pop(key, None)  # free the probe buffers
            if probe is not None:
                self._acblas_retired.append(probe[1])
        except Exception:
            self._acblas_disabled = True
            _diag(f"selftest FAILED n={self.n} k={self.k}: {traceback.format_exc()}")

    def _acblas_state(self, q: torch.Tensor, acc: torch.Tensor):
        # keyed by thread so per-thread q/acc scratch stays valid; a plain dict
        # (not threading.local) so pybind objects are never freed by TLS teardown.
        states = self._acblas_states
        key = (threading.get_ident(), q.shape[0], self.n, self.k)
        state = states.get(key)
        ptrs = (q.data_ptr(), acc.data_ptr(), self.weight.data_ptr())
        if state is not None and state[0] == ptrs:
            return state[1]
        prebuilt = _load_prebuilt()
        _diag(f"state_begin n={self.n} k={self.k} M={q.shape[0]} prebuilt={prebuilt is not None}")
        if prebuilt is not None:
            gemm = prebuilt(
                q,
                self.weight,
                acc,
                _thread_workspace(q.device),
                _ALGO_PICK,
            )
        else:
            ext = _load_ext()
            gemm = ext.Int8Gemm(
                q,
                self.weight,
                acc,
                _thread_workspace(q.device),
                _ALGO_PICK,
            )
        states[key] = (ptrs, gemm)
        if state is not None and state[1] is not gemm:
            self._acblas_retired.append(state[1])
        if key not in _diag_states:
            _diag_states.add(key)
            _diag(
                f"state n={self.n} k={self.k} M={key[1]} algo={gemm.algo()} "
                f"ws_need={gemm.workspace_required()} {_diag_stream()}"
            )
        return gemm

    def forward_quantized(
        self,
        input_q: torch.Tensor,
        input_scale: torch.Tensor,
        *,
        output_dtype: torch.dtype,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_q.ndim == 0 or input_q.shape[-1] != self.k:
            raise ValueError(f"Expected quantized activation [..., {self.k}], got {input_q.shape}")
        if (
            input_q.dtype != torch.int8
            or input_scale.dtype != torch.float32
            or input_scale.shape != (*input_q.shape[:-1], 1)
            or input_q.device != self.weight.device
            or input_scale.device != input_q.device
            or not input_q.is_contiguous()
            or not input_scale.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous INT8 activation and FP32 scale [..., 1] "
                "on the Linear weight device"
            )

        output_shape = (*input_q.shape[:-1], self.n)
        if input_q.ndim != 2 or input_q.shape[-1] != self.k:
            input_q = input_q.view(-1, self.k)
        if input_scale.ndim != 2 or input_scale.shape[-1] != 1:
            input_scale = input_scale.view(-1, 1)
        rows = input_q.shape[0]
        if rows == 0:
            return input_q.new_empty(output_shape, dtype=output_dtype)

        if rows > _MAX_ROWS and not (
            _SINGLE_GEMM_1024
            and rows <= 4096
            and self.n == 1024
            and self.k in (2048, 3072)
            and self.bias is None
            and output_dtype == torch.bfloat16
            and out is None
            and self._fast_linear is not None
            and self._alloc_op
        ):
            return self._forward_chunked(input_q, input_scale, output_dtype, out)

        output = self._forward_one(input_q, input_scale, output_dtype, out)
        return output if output.shape == output_shape else output.view(output_shape)

    def _forward_chunked(
        self,
        input_q: torch.Tensor,
        input_scale: torch.Tensor,
        output_dtype: torch.dtype,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Split M into acc-sized rows; each row is an independent GEMM output."""
        rows = input_q.shape[0]
        if (
            out is None
            or output_dtype != torch.bfloat16
            or out.dtype != torch.bfloat16
            or out.device != input_q.device
            or out.shape != (rows, self.n)
            or not out.is_contiguous()
        ):
            out = input_q.new_empty((rows, self.n), dtype=torch.bfloat16)
        output = out
        for start in range(0, rows, _MAX_ROWS):
            end = min(start + _MAX_ROWS, rows)
            self._forward_one(
                input_q[start:end],
                input_scale[start:end],
                torch.bfloat16,
                output[start:end],
            )
        if output.dtype != output_dtype:
            output = output.to(output_dtype)
        return output

    def _forward_one(
        self,
        input_q: torch.Tensor,
        input_scale: torch.Tensor,
        output_dtype: torch.dtype,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows = input_q.shape[0]
        pad = _pad_rows(rows)
        if pad > rows and not _can_extend(input_q, pad):
            pad = rows
        if out is not None and (
            output_dtype != torch.bfloat16
            or out.dtype != torch.bfloat16
            or out.device != input_q.device
            or out.shape != (rows, self.n)
            or not out.is_contiguous()
        ):
            out = None
        bias = self.bias if self.bias is not None else None

        # One C++ call that also allocates the int32 accumulator and the output:
        # removes the per-call Python tensor churn for the common no-`out` case.
        if (
            self._fast_linear is not None
            and self._alloc_op
            and output_dtype == torch.bfloat16
            and (bias is None or bias.dtype == torch.bfloat16)
            and out is None
        ):
            _set_inflight(self._inflight_fast, rows)
            try:
                return self._fast_linear.run_fast_alloc(
                    input_q,
                    input_scale,
                    self.weight_scale,
                    bias if bias is not None else _NO_BIAS,
                    _thread_workspace(input_q.device),
                )
            except Exception:
                # Never fail a request on the newer entry point: disable it and
                # fall through to the proven run_fast path below.
                self._alloc_op = False
                _diag(
                    f"run_fast_alloc unavailable n={self.n} k={self.k} M={rows}: "
                    f"{traceback.format_exc()}"
                )
            finally:
                _clear_inflight()

        # A failed run_fast_alloc cannot use the capped Python accumulator.
        # The chunk sizes are bounded, so their _forward_one calls cannot recurse.
        if rows > _MAX_ROWS:
            return self._forward_chunked(input_q, input_scale, output_dtype, out)
        acc = None if self._acblas_disabled else _acc_scratch(pad, self.n, input_q.device)
        if acc is None:
            raise RuntimeError("acblasLt backend unavailable (DeepGEMM is not a fallback)")

        # Single C++ call: pads q, finds the cached plan, runs GEMM+dequant and
        # allocates the output. Python performs no per-call state bookkeeping.
        if (
            self._fast_linear is not None
            and output_dtype == torch.bfloat16
            and (bias is None or bias.dtype == torch.bfloat16)
        ):
            _set_inflight(self._inflight_fast, rows)
            try:
                return self._fast_linear.run_fast(
                    input_q,
                    input_scale,
                    self.weight_scale,
                    acc,
                    out if out is not None else torch.Tensor(),
                    bias if bias is not None else _NO_BIAS,
                    _thread_workspace(input_q.device),
                )
            except Exception:
                self._acblas_disabled = True
                _diag(
                    f"fast gemm FAILED n={self.n} k={self.k} M={rows}: "
                    f"{traceback.format_exc()}"
                )
                raise
            finally:
                _clear_inflight()

        # Legacy fixed-shape op (older builds / JIT fallback).
        if (
            _load_prebuilt() is not None
            and output_dtype == torch.bfloat16
            and (bias is None or bias.dtype == torch.bfloat16)
        ):
            output = (
                out
                if out is not None
                else input_q.new_empty((rows, self.n), dtype=torch.bfloat16)
            )
            _set_inflight(self._inflight_fused, rows)
            try:
                gemm = self._acblas_state(input_q, acc)
                gemm.run(
                    input_scale,
                    self.weight_scale,
                    output,
                    rows,
                    bias if bias is not None else _NO_BIAS,
                )
            except Exception:
                self._acblas_disabled = True
                _diag(
                    f"fused gemm FAILED n={self.n} k={self.k} M={rows}: "
                    f"{traceback.format_exc()}"
                )
                raise
            finally:
                _clear_inflight()
            return output

        acc = self._gemm_into_acc(input_q)
        acc_rows = acc if acc.shape[0] == rows else _acc_scratch(rows, self.n, input_q.device)
        if acc_rows is None:
            raise RuntimeError("acblasLt acc scratch unavailable")
        output = out if out is not None else input_q.new_empty((rows, self.n), dtype=torch.bfloat16)
        _dequant(acc_rows, input_scale, self.weight_scale, output, bias=bias)
        if output.dtype != output_dtype:
            output = output.to(output_dtype)
        return output

    @staticmethod
    def _run_gemm_only(gemm) -> None:
        """Matmul without the epilogue (prebuilt op exposes run_gemm separately)."""
        run_gemm = getattr(gemm, "run_gemm", None)
        if run_gemm is not None:
            run_gemm()
        else:
            gemm.run()

    def _gemm_into_acc(self, input_q: torch.Tensor):
        """Run the GEMM for ``input_q`` and return the padded int32 accumulator.

        Returns ``None`` when the backend cannot run (already falling back).
        The accumulator lives in thread-local scratch and must be consumed on
        the same stream before another GEMM of the same shape reuses it.
        """
        rows = input_q.shape[0]
        pad = _pad_rows(rows)
        if pad > rows and not _can_extend(input_q, pad):
            pad = rows
        acc = _acc_scratch(pad, self.n, input_q.device)
        if acc is None or self._acblas_disabled:
            raise RuntimeError("acblasLt backend unavailable (DeepGEMM is not a fallback)")
        try:
            _set_inflight(self._inflight_gemm, rows)
            fast = self._fast_linear
            if fast is not None:
                # Reuses run_fast's plan cache and refreshes the A/acc pointers
                # in place; never constructs/destroys a plan per call.
                fast.run_gemm_fast(
                    input_q, acc, _thread_workspace(input_q.device)
                )
            else:
                gemm = self._acblas_state(input_q, acc)
                self._run_gemm_only(gemm)
            _clear_inflight()
        except Exception:
            _clear_inflight()
            self._acblas_disabled = True
            _diag(f"gemm run FAILED n={self.n} k={self.k} M={rows}: {traceback.format_exc()}")
            logger.exception("acblasLt INT8 GEMM failed")
            raise
        return acc

    def _quantize_2d(self, input_2d: torch.Tensor, reuse_scratch: bool):
        q_buf = scale_buf = None
        if reuse_scratch:
            q_buf, scale_buf = self._quant_buffers(
                input_2d.shape[0], self.k, input_2d.device
            )
        return _per_token_quant_int8_2d(input_2d, q_buf, scale_buf)

    def _acc_result(self, input_q: torch.Tensor, input_scale: torch.Tensor):
        acc = self._gemm_into_acc(input_q)
        if acc is None:
            raise RuntimeError("acblasLt int32 GEMM unavailable")
        return acc, input_scale, input_q.shape[0]

    def forward_quantized_int32(self, input: torch.Tensor):
        """Quantize+GEMM and return ``(acc, act_scale, rows)`` without dequant.

        Used by the int32-fused SiLU path; ``acc`` has padded rows but only
        ``rows`` are valid.
        """
        if input.shape[-1] != self.k:
            raise ValueError(f"W8A8 Linear expected input K={self.k}, got {input.shape[-1]}")
        input_2d = input if input.ndim == 2 else input.reshape(-1, self.k)
        if input_2d.shape[0] == 0:
            raise RuntimeError("no tokens to fuse")
        if input_2d.shape[0] > _MAX_ROWS:
            raise RuntimeError(
                f"acblasLt int32 path expects <= {_MAX_ROWS} rows; "
                "the decoder should use the quant/SiLU path for larger batches"
            )
        q, scale = self._quantize_2d(
            input_2d, reuse_scratch=input_2d is input and input_2d.is_contiguous()
        )
        return self._acc_result(q, scale)

    def _forward_rmsnorm_quantized_int32_impl(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float
    ):
        """RMSNorm+quant+GEMM returning ``(acc, act_scale, rows)``."""
        if (
            x.ndim != 2
            or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or weight.device != x.device
            or weight.shape != (self.k,)
            or not weight.is_contiguous()
            or not x.is_contiguous()
        ):
            raise RuntimeError("acblasLt int32 RMSNorm path unsupported for this input")

        if x.shape[0] > _MAX_ROWS:
            raise RuntimeError(
                f"acblasLt int32 path expects <= {_MAX_ROWS} rows; "
                "the decoder should use the quant/SiLU path for larger batches"
            )
        q_buf, s_buf = self._quant_buffers(x.shape[0], self.k, x.device)
        _set_inflight(self._inflight_rmsnorm, x.shape[0])
        try:
            q, scale = rmsnorm_per_token_quant_int8_dense(
                x, weight, eps, out_q=q_buf, out_scale=s_buf
            )
        finally:
            _clear_inflight()
        return self._acc_result(q, scale)

    def silu_and_mul_quant_int32_from_acc(
        self,
        acc: torch.Tensor,
        act_scale: torch.Tensor,
        w_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        rows: Optional[int] = None,
    ):
        """Dequant+SiLU+mul+quant from the up-projection acc; returns (q, scale)."""
        width = 2 * self.k
        if acc.dtype != torch.int32 or acc.shape[-1] != width:
            raise ValueError(f"expected int32 gate|up [{width}], got {acc.shape}")
        rows = acc.shape[0] if rows is None else rows
        q_buf, s_buf = self._quant_buffers(rows, self.k, acc.device)
        _set_inflight(self._inflight_silu, rows)
        try:
            q, scale = silu_mul_per_token_quant_int8_dense_from_acc(
                acc,
                act_scale,
                w_scale,
                bias=bias,
                rows=rows,
                out_q=q_buf,
                out_scale=s_buf,
            )
        finally:
            _clear_inflight()
        return q, scale

    def forward_silu_and_mul_from_acc(
        self,
        acc: torch.Tensor,
        act_scale: torch.Tensor,
        w_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        rows: Optional[int] = None,
    ) -> torch.Tensor:
        """Dequant+SiLU+mul+quant from the up-projection's int32 accumulator."""
        q, scale = self.silu_and_mul_quant_int32_from_acc(
            acc, act_scale, w_scale, bias, rows=rows
        )
        return self.forward_quantized(q, scale, output_dtype=torch.bfloat16)

    def forward_prequantized_int32(
        self, input_q: torch.Tensor, input_scale: torch.Tensor
    ):
        """GEMM only on an already-quantised activation; returns (acc, scale, rows)."""
        rows = input_q.shape[0]
        if rows > _MAX_ROWS:
            raise RuntimeError(
                f"acblasLt int32 path expects <= {_MAX_ROWS} rows, got {rows}"
            )
        return self._acc_result(input_q, input_scale)

    def dequant_add(
        self,
        acc: torch.Tensor,
        act_scale: torch.Tensor,
        w_scale: torch.Tensor,
        residual: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        rows: Optional[int] = None,
    ) -> torch.Tensor:
        """out = residual + bf16(acc * act_scale * w_scale + bias)."""
        rows = acc.shape[0] if rows is None else rows
        if acc.dtype != torch.int32 or acc.shape[-1] != self.n:
            raise ValueError(f"expected int32 acc [rows, {self.n}], got {acc.shape}")
        if (
            residual.dtype != torch.bfloat16
            or residual.shape != (rows, self.n)
            or not residual.is_contiguous()
        ):
            raise ValueError("residual must be contiguous bf16 [rows, N]")
        out = torch.empty((rows, self.n), dtype=torch.bfloat16, device=acc.device)
        block = _DEQUANT_BLOCK
        grid = (rows, triton.cdiv(self.n, block))
        _dequant_add_kernel[grid](
            acc,
            act_scale,
            w_scale,
            bias if bias is not None else acc,
            residual,
            out,
            n_cols=self.n,
            BLOCK=block,
            HAS_BIAS=bias is not None,
            num_warps=_DEQUANT_WARPS,
            num_stages=1,
        )
        return out

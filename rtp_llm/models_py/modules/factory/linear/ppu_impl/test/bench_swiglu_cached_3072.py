"""Standalone PPU test: run with python3 from a source checkout with nvcc."""
import ctypes
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

import torch

WRAPPER = r"""
#include "rtp_llm/models_py/bindings/ppu/kernels/acblaslt_int8_fused.cu"
extern "C" void run(int cached, int rows, const int32_t* a, const float* s,
                    const float* w, int8_t* q, float* scale, cudaStream_t stream) {
  using namespace rtp_llm;
  if (cached) {
    invokeAcblasltInt8SiluMulQuantFromAcc(a, s, w, nullptr, q, scale, rows, 6144, false, false, stream);
  } else {
    silu_mul_quant_from_acc_kernel<<<rows, 256, 0, stream>>>(
        a, s, w, nullptr, q, scale, 3072, false, false);
  }
}
"""


def compare(run, m):
    a = torch.randint(-200000, 200001, (m, 6144), dtype=torch.int32, device="cuda")
    s = torch.rand(m, device="cuda") * 0.01
    w = torch.rand(6144, device="cuda") * 0.01
    if m > 1:
        a[0].zero_()
    outputs = [(torch.empty((m, 3072), dtype=torch.int8, device="cuda"),
                torch.empty(m, device="cuda")) for _ in range(2)]
    stream = torch.cuda.current_stream()
    args = [(i, m, *(x.data_ptr() for x in (a, s, w, *outputs[i])), stream.cuda_stream)
            for i in range(2)]
    for _ in range(5):
        for arg in args:
            run(*arg)
    for a_out, b_out in zip(*outputs):
        torch.testing.assert_close(a_out, b_out, rtol=0, atol=0)
    if m > 1:
        assert outputs[1][0][0].count_nonzero().item() == 0
    times = [[], []]
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for rep in range(8):
        for i in (rep % 2, 1 - rep % 2):
            start.record()
            for _ in range(50):
                run(*args[i])
            end.record()
            end.synchronize()
            times[i].append(start.elapsed_time(end) * 1000 / 50)
    old, new = [round(statistics.median(t), 3) for t in times]
    print(json.dumps(dict(m=m, exact=True, original_us=old, cached_us=new)), flush=True)


def main():
    os.environ["PPU_QWEN3_W8A8_KERNEL_FUSION"] = "all"
    root = next(p for p in Path(__file__).resolve().parents
                if (p / "rtp_llm/models_py/bindings/ppu/kernels/acblaslt_int8_fused.cu").exists())
    torch.manual_seed(49641)
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "compare.cu"
        lib = Path(d) / "compare.so"
        src.write_text(WRAPPER)
        subprocess.run(["nvcc", "-O3", "-std=c++17", "--shared", "-Xcompiler",
                        "-fPIC", "-I", str(root), str(src), "-o", str(lib)], check=True)
        run = ctypes.CDLL(str(lib)).run
        run.restype = None
        run.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 6
        for m in (1, 6, 38, 48, 127, 256, 641, 1024, 1520, 2048):
            compare(run, m)


if __name__ == "__main__":
    main()

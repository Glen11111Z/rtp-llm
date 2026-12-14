"""Compare reference artifacts exported by ``dump_qwen3_ppu_int8_baseline``.

The comparisons are exact on purpose: fusion only changes how the same INT8
quantization is produced, so hidden states, logits and sampled tokens must be
bit-identical across the versions under test.  Optional ``producer_q`` /
``producer_scale`` arrays are compared when present.

Usage:
    python test_qwen3_ppu_int8_fusion_baseline_consistency.py \
        --reference base.npz --candidate cand.npz [--report report.json]
"""

import argparse
import json
from pathlib import Path
import sys
import unittest

import numpy as np


REQUIRED_KEYS = (
    "input_ids",
    "hidden_layers",
    "final_hidden",
    "logits",
    "next_token_id",
)

# Fields that legitimately differ across versions under test.
VOLATILE_META = frozenset(
    {
        "git_commit",
        "source_root",
        "source_hashes",
        "mode",
        "device",
        "torch",
        "triton",
        "deep_gemm",
    }
)

STABLE_META = (
    "dtype",
    "tp_size",
    "rank",
    "layer_ids",
    "hidden_width",
    "seed",
    "input_ids",
    "max_total_tokens",
    "checkpoint",
)


def load_artifact(path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    if "meta" not in arrays:
        raise ValueError(f"{path}: missing meta array")
    meta = json.loads(str(arrays.pop("meta")))
    return {"arrays": arrays, "meta": meta}


def _equal(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.dtype.kind in "fc":
        equal = left == right
        nan = np.isnan(left) & np.isnan(right)
        return equal | nan
    return left == right


def _first_mismatch(left: np.ndarray, right: np.ndarray):
    unequal = ~_equal(left, right)
    if not unequal.any():
        return None
    index = tuple(int(value) for value in np.argwhere(unequal)[0])
    return {
        "index": list(index),
        "reference": left[index].item(),
        "candidate": right[index].item(),
    }


def compare_arrays(left: np.ndarray, right: np.ndarray) -> dict:
    if left.shape != right.shape:
        return {
            "ok": False,
            "error": f"shape mismatch {left.shape} vs {right.shape}",
        }
    if left.dtype != right.dtype:
        return {
            "ok": False,
            "error": f"dtype mismatch {left.dtype} vs {right.dtype}",
        }
    equal = _equal(left, right)
    mismatch_count = int(equal.size - int(equal.sum()))
    result = {
        "ok": mismatch_count == 0,
        "elements": int(equal.size),
        "mismatch_count": mismatch_count,
    }
    if mismatch_count:
        result["first_mismatch"] = _first_mismatch(left, right)
        if left.dtype.kind in "fc":
            close = np.isclose(
                left.astype(np.float64),
                right.astype(np.float64),
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
            )
            result["close_mismatch_count"] = int(close.size - int(close.sum()))
            result["max_abs_diff"] = float(
                np.nanmax(np.abs(left.astype(np.float64) - right.astype(np.float64)))
            )
    return result


def compare_meta(reference: dict, candidate: dict) -> dict:
    mismatches = []
    for field in STABLE_META:
        left = reference.get(field)
        right = candidate.get(field)
        if field == "checkpoint":
            left = None if left is None else left.get("files")
            right = None if right is None else right.get("files")
        if left != right:
            mismatches.append(
                {
                    "field": field,
                    "reference": left,
                    "candidate": right,
                }
            )
    return {"ok": not mismatches, "mismatches": mismatches}


def compare_artifacts(reference_path, candidate_path) -> dict:
    reference = load_artifact(reference_path)
    candidate = load_artifact(candidate_path)
    report = {
        "reference": str(reference_path),
        "candidate": str(candidate_path),
        "arrays": {},
        "errors": [],
        "ok": True,
    }
    report["meta"] = compare_meta(reference["meta"], candidate["meta"])
    if not report["meta"]["ok"]:
        report["ok"] = False

    reference_arrays = reference["arrays"]
    candidate_arrays = candidate["arrays"]
    for key in REQUIRED_KEYS:
        if key not in reference_arrays or key not in candidate_arrays:
            report["errors"].append(f"required array {key!r} is missing")
            report["ok"] = False
    for key in sorted(set(reference_arrays) & set(candidate_arrays)):
        result = compare_arrays(reference_arrays[key], candidate_arrays[key])
        report["arrays"][key] = result
        if not result["ok"]:
            report["ok"] = False
    for key in sorted(set(reference_arrays) - set(candidate_arrays)):
        if key not in REQUIRED_KEYS:
            report["errors"].append(f"array {key!r} only exists in reference")
            report["ok"] = False
    if report["errors"]:
        report["ok"] = False
    return report


def _write_synthetic(path: Path, *, token=7, q_value=3, scale_value=0.001):
    meta = {
        "dtype": "torch.bfloat16",
        "tp_size": 1,
        "rank": 0,
        "layer_ids": [0, 1],
        "hidden_width": 4,
        "seed": 1,
        "input_ids": [1, 2, 3],
        "max_total_tokens": 64,
        "checkpoint": {"model_path": "/tmp/model", "files": {"config.json": {"size": 1, "sha256": "abc"}}},
        "mode": "off",
        "git_commit": "deadbeef",
    }
    np.savez_compressed(
        path,
        input_ids=np.asarray([1, 2, 3], dtype=np.int64),
        hidden_layers=np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4),
        final_hidden=np.arange(3 * 4, dtype=np.float32).reshape(3, 4),
        logits=np.arange(3 * 8, dtype=np.float32).reshape(3, 8),
        next_token_id=np.asarray([token], dtype=np.int64),
        producer_q=np.full((3, 4), q_value, dtype=np.int8),
        producer_scale=np.full((3, 1), scale_value, dtype=np.float32),
        meta=np.asarray(json.dumps(meta, sort_keys=True)),
    )


def _cli(argv) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = compare_artifacts(args.reference, args.candidate)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n")
    print(text)
    if report["errors"]:
        return 2
    return 0 if report["ok"] else 1


def _main_is_cli(argv) -> bool:
    return any(argument.startswith("--") for argument in argv[1:])


class TestBaselineConsistency(unittest.TestCase):
    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.reference = self.root / "reference.npz"
        self.candidate = self.root / "candidate.npz"
        _write_synthetic(self.reference)

    def tearDown(self):
        self._tmp.cleanup()

    def _copy(self):
        import shutil

        shutil.copyfile(self.reference, self.candidate)

    def test_identical_artifacts_pass(self):
        self._copy()
        report = compare_artifacts(self.reference, self.candidate)
        self.assertTrue(report["ok"], report)
        self.assertTrue(report["meta"]["ok"])
        self.assertTrue(report["arrays"]["hidden_layers"]["ok"])

    def test_single_int8_value_mismatch_is_located(self):
        self._copy()
        with np.load(self.candidate, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        arrays["producer_q"][1, 2] += 1
        np.savez_compressed(self.candidate, **arrays)
        report = compare_artifacts(self.reference, self.candidate)
        self.assertFalse(report["ok"])
        result = report["arrays"]["producer_q"]
        self.assertEqual(result["mismatch_count"], 1)
        self.assertEqual(result["first_mismatch"]["index"], [1, 2])
        self.assertEqual(result["first_mismatch"]["reference"], 3)
        self.assertEqual(result["first_mismatch"]["candidate"], 4)

    def test_single_scale_mismatch_is_located(self):
        self._copy()
        with np.load(self.candidate, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        arrays["producer_scale"][2, 0] = np.float32(0.002)
        np.savez_compressed(self.candidate, **arrays)
        report = compare_artifacts(self.reference, self.candidate)
        result = report["arrays"]["producer_scale"]
        self.assertFalse(result["ok"])
        self.assertEqual(result["first_mismatch"]["index"], [2, 0])
        self.assertEqual(result["mismatch_count"], 1)

    def test_token_id_mismatch_fails(self):
        _write_synthetic(self.candidate, token=8)
        report = compare_artifacts(self.reference, self.candidate)
        self.assertFalse(report["ok"])
        self.assertFalse(report["arrays"]["next_token_id"]["ok"])

    def test_volatile_meta_is_ignored(self):
        self._copy()
        with np.load(self.candidate, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        meta = json.loads(str(arrays["meta"]))
        meta["git_commit"] = "different"
        meta["source_hashes"] = {"qwen3.py": "different"}
        meta["mode"] = "all"
        arrays["meta"] = np.asarray(json.dumps(meta, sort_keys=True))
        np.savez_compressed(self.candidate, **arrays)
        self.assertTrue(compare_artifacts(self.reference, self.candidate)["ok"])

    def test_checkpoint_hash_mismatch_fails(self):
        self._copy()
        with np.load(self.candidate, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        meta = json.loads(str(arrays["meta"]))
        meta["checkpoint"]["files"]["config.json"]["sha256"] = "other"
        arrays["meta"] = np.asarray(json.dumps(meta, sort_keys=True))
        np.savez_compressed(self.candidate, **arrays)
        report = compare_artifacts(self.reference, self.candidate)
        self.assertFalse(report["ok"])
        self.assertEqual(report["meta"]["mismatches"][0]["field"], "checkpoint")

    def test_shape_mismatch_is_an_error(self):
        self._copy()
        with np.load(self.candidate, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        arrays["final_hidden"] = arrays["final_hidden"][:, :2]
        np.savez_compressed(self.candidate, **arrays)
        report = compare_artifacts(self.reference, self.candidate)
        self.assertFalse(report["ok"])
        self.assertFalse(report["arrays"]["final_hidden"]["ok"])
        self.assertIn("shape mismatch", report["arrays"]["final_hidden"]["error"])

    def test_missing_required_array_is_an_error(self):
        self._copy()
        with np.load(self.candidate, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        del arrays["logits"]
        np.savez_compressed(self.candidate, **arrays)
        report = compare_artifacts(self.reference, self.candidate)
        self.assertFalse(report["ok"])
        self.assertTrue(any("logits" in error for error in report["errors"]))


if __name__ == "__main__":
    if _main_is_cli(sys.argv):
        sys.exit(_cli(sys.argv[1:]))
    import unittest

    unittest.main()

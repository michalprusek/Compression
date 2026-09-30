"""The fp16 -> int8 cache converter must produce exactly what the embedding pipeline writes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_matches_pipeline_int8_encoding(tmp_path, monkeypatch):
    from r1_convert_fp16_cache_to_int8 import convert_shard

    from bench.retrieval.late_interaction import _quantize

    rng = np.random.default_rng(0)
    x = rng.standard_normal((57, 128)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    lens = np.array([20, 37], dtype=np.int32)
    src = tmp_path / "mv_00000_0_2.npz"
    np.savez(src, kind="list", q=x.astype(np.float16), scale=np.ones((57, 1), np.float16), lens=lens)

    monkeypatch.setenv("BENCH_STORE_FP16", "1")  # must be ignored by the converter
    r = convert_shard(src, tmp_path / "out.npz")
    z = np.load(tmp_path / "out.npz")

    monkeypatch.delenv("BENCH_STORE_FP16")
    q_ref, s_ref = _quantize(x.astype(np.float16).astype(np.float32))
    assert z["q"].dtype == np.int8
    assert np.array_equal(z["q"], q_ref) and np.array_equal(z["scale"], s_ref)
    assert np.array_equal(z["lens"], lens) and str(z["kind"]) == "list"
    assert r["max_abs_err"] < 0.02

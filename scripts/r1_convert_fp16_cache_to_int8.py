"""Re-encode a full-precision (fp16) multi-vector cache into the pipeline's int8 cache format.

Two MMDocIR caches (ColPali v1.3 and the ColEmbed prefix-128 control) were embedded on
2026-07-28 with BENCH_STORE_FP16=1, while every other cache the paper scores is int8. This
script applies the SAME per-token absmax int8 quantizer the embedding pipeline uses
(bench.retrieval.late_interaction._quantize, default branch) to the stored fp16 values, so the
two cells can be re-scored on the int8 substrate without re-embedding.

The source cache is never modified: the output goes to a NEW directory (a new model name, e.g.
<model>-int8), so both substrates stay on disk and provenance stays readable.

    python scripts/r1_convert_fp16_cache_to_int8.py SRC_DIR DST_DIR
"""
import os
import sys
from pathlib import Path

import numpy as np


def quantize_int8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pipeline's int8 branch, forced regardless of BENCH_STORE_FP16."""
    from bench.retrieval import late_interaction as li

    saved = os.environ.pop("BENCH_STORE_FP16", None)
    try:
        return li._quantize(x)
    finally:
        if saved is not None:
            os.environ["BENCH_STORE_FP16"] = saved


def convert_shard(src: Path, dst: Path) -> dict:
    z = np.load(src, allow_pickle=False)
    if z["q"].dtype == np.int8:
        raise ValueError(f"{src} is already int8")
    x = z["q"].astype(np.float32) * z["scale"].astype(np.float32)
    q, scale = quantize_int8(x)
    out = {k: z[k] for k in z.files if k not in ("q", "scale")}
    out["q"], out["scale"] = q, scale
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.rename(dst)
    back = q.astype(np.float32) * scale.astype(np.float32)
    return {"shape": list(q.shape), "max_abs_err": float(np.abs(back - x).max()),
            "tokens": int(q.shape[0] if q.ndim == 2 else q.shape[0] * q.shape[1])}


def main(src_dir: str, dst_dir: str) -> None:
    src, dst = Path(src_dir), Path(dst_dir)
    shards = sorted(src.glob("mv_*.npz"))
    assert shards, f"no mv_*.npz in {src}"
    dst.mkdir(parents=True, exist_ok=True)
    worst = 0.0
    for s in shards:
        target = dst / s.name
        if target.exists():
            continue
        r = convert_shard(s, target)
        worst = max(worst, r["max_abs_err"])
    # verify: same shard set, same shapes and lens, int8 codes
    for s in shards:
        a, b = np.load(s), np.load(dst / s.name)
        assert b["q"].dtype == np.int8 and b["q"].shape == a["q"].shape, s.name
        assert set(a.files) == set(b.files), s.name
        if "lens" in a.files:
            assert np.array_equal(a["lens"], b["lens"]), s.name
    print(f"{len(shards)} shards -> {dst}; max |dequant - fp16| over converted shards = {worst:.4g}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

"""Derive an int8 multi-vector cache from a full-precision one, chunk file by chunk file.

Why derive instead of embed twice. The int8 and fp16 indexes of one checkpoint are used to
ask whether the int8 substrate is manufacturing a compression verdict. Two independent
embedding runs answer that question badly: bf16 forward passes are nondeterministic, so any
disagreement mixes quantization with run-to-run noise. Requantizing ONE forward pass leaves
quantization as the only difference, which is the comparison that was wanted.

It is also much cheaper: no GPU, no model, one streaming pass over the cache.

    PYTHONPATH=src:scripts python scripts/r1_derive_int8_cache.py \\
        --src data/index/vidore_v3/nemoret-colembed-3b-v1-fp16/image/mv_pooled_all \\
        --dst data/index/vidore_v3/nemoret-colembed-3b-v1/image/mv_pooled_all

Quantization goes through ``bench.retrieval.late_interaction._quantize`` -- the same function
the embedding path calls -- rather than a reimplementation, so a derived cache is byte-identical
to what embedding straight to int8 would have written from these same vectors.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def derive_chunk(src_file: Path, dst_file: Path) -> dict:
    """Requantize one chunk. Returns per-chunk stats; writes atomically."""
    from bench.retrieval.late_interaction import _quantize

    z = np.load(src_file, allow_pickle=False)
    kind = str(z["kind"])
    x = z["q"].astype(np.float32) * z["scale"].astype(np.float32)
    q, scale = _quantize(x)
    if q.dtype != np.int8:
        raise RuntimeError(
            f"_quantize returned {q.dtype}, not int8 — BENCH_STORE_FP16 is set in this "
            "process. Refusing to write a full-precision copy under an int8 cache name."
        )
    payload = {"kind": kind, "q": q, "scale": scale}
    if kind == "list":
        payload["lens"] = z["lens"]

    tmp = dst_file.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    tmp.rename(dst_file)

    back = q.astype(np.float32) * scale.astype(np.float32)
    return {
        "max_abs_err": float(np.abs(back - x).max()),
        "n_values": int(x.size),
        # a token is padding iff its whole row is zero; requantizing must not change that,
        # or page lengths shift and every byte count downstream shifts with them
        "n_real_tokens_src": int((np.linalg.norm(x, axis=-1) > 1e-6).sum()),
        "n_real_tokens_dst": int((np.linalg.norm(back, axis=-1) > 1e-6).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="full-precision cache dir (mv_*.npz)")
    ap.add_argument("--dst", required=True, help="int8 cache dir to create")
    ap.add_argument("--limit", type=int, default=0, help="stop after N chunks (for a dry check)")
    # Requantizing is ~1 GB of I/O and a few seconds of numpy per chunk, and chunks are
    # independent, so one process leaves a 96-core box idle for hours. Sharding is over the
    # sorted file list; each shard writes only its own files, and the atomic tmp+rename means
    # two shards cannot corrupt one output even if their ranges were to overlap.
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    a = ap.parse_args()
    if not (0 <= a.shard < a.n_shards):
        raise SystemExit(f"--shard must be in [0, --n-shards={a.n_shards})")

    # A stale `export BENCH_STORE_FP16=1` in the shell would make _quantize emit fp16 into a
    # directory named for int8, and every reader would load it happily. Fail here instead.
    if os.environ.get("BENCH_STORE_FP16") == "1":
        print("BENCH_STORE_FP16=1 is exported; unset it before deriving an int8 cache.",
              file=sys.stderr)
        return 2

    src, dst = Path(a.src), Path(a.dst)
    files = sorted(src.glob("mv_*.npz"))
    if not files:
        print(f"no mv_*.npz in {src}", file=sys.stderr)
        return 2
    dst.mkdir(parents=True, exist_ok=True)

    worst = 0.0
    n_done = n_skipped = 0
    for i, f in enumerate(files):
        if a.limit and i >= a.limit:
            break
        if i % a.n_shards != a.shard:
            continue
        out = dst / f.name
        if out.exists():
            n_skipped += 1
            continue
        st = derive_chunk(f, out)
        if st["n_real_tokens_src"] != st["n_real_tokens_dst"]:
            raise RuntimeError(
                f"{f.name}: requantization changed the real-token count "
                f"{st['n_real_tokens_src']} -> {st['n_real_tokens_dst']}. Page lengths feed "
                "every byte-per-page number; refusing to continue."
            )
        worst = max(worst, st["max_abs_err"])
        n_done += 1
        if n_done % 25 == 0:
            print(f"  {n_done}/{len(files)} chunks, worst abs err so far {worst:.2e}", flush=True)

    print(f"shard {a.shard}/{a.n_shards}: derived {n_done} chunk(s), skipped {n_skipped} "
          f"existing, worst abs err {worst:.2e}")
    print(f"  src {src}\n  dst {dst}")
    # int8 stores a per-token absmax scale over an L2-normalized token, so the worst possible
    # error is half a step = absmax/254 <= 1/254. Anything above that is not quantization.
    if worst > 1 / 254:
        print(f"WARNING: worst error {worst:.3e} exceeds the int8 half-step bound {1/254:.3e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

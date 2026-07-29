"""Build a prefix-truncated ColEmbed cache by slicing an existing one, not by re-embedding.

Prefix truncation is a pure function of the stored vectors: keep the first k coordinates and
re-normalise. Re-running the encoder to obtain that costs roughly an hour or two per width;
slicing the cache is minutes, and the float operation is identical to what the d128 config
performs inside the adapter (transforms.truncate_multivectors: slice, then L2 renorm).

USE --fp16 FOR ANYTHING THAT COMPARES WIDTHS. The composite differs from the adapter even
though the float step matches: the adapter truncates the encoder's fp32 output and quantizes
ONCE, while this script re-quantizes an already-int8 cache, so the grid is set per width. That
is not a rounding detail -- at width 2048 the result used 51 of 255 code levels, which depressed
`full` to 0.6164, BELOW the 1024 rung's 0.6307 (impossible for truncation), and inverted that
width's deficit to -0.0147. See scripts/_c17_fp16_ladder.sh. The dose-response table the paper
ships is the fp16 ladder for exactly this reason.

The cache stores int8 codes plus a per-token absmax scale. Truncation has to happen in the
dequantized space -- slicing codes and keeping the old scale would silently rescale every
vector, because the absmax of the first k coordinates is not the absmax of all d. So each
shard is dequantized, sliced, re-normalised and re-quantized with a fresh scale.

Validation: run with --width 128 and compare the spectrum against the d128 checkpoint's own
cache -- they agree exactly (k90 = 100, usable width 78.7%), which is what makes the shortcut
trustworthy for the widths that have no checkpoint. Validate on the SAME substrate as the ladder
you are building, or the check passes on a cache you are not going to use.

    python scripts/r1_make_trunc_cache.py --src-model nemotron-colembed-v2-8b \
        --dataset vidore_v3 --width 1024
"""
import argparse
import shutil
from pathlib import Path

import numpy as np


def truncate_shard(path: Path, out: Path, width: int, store_fp16: bool) -> int:
    z = np.load(path)
    if "q" not in z.files:
        shutil.copy2(path, out)
        return 0
    q, scale = z["q"], z["scale"]
    x = q.astype(np.float32) * scale.astype(np.float32)      # dequantize
    x = x[..., :width]                                        # prefix slice
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    x = x / np.maximum(n, 1e-9)                               # L2 renormalise, as the adapter does
    out_d = {k: z[k] for k in z.files if k not in ("q", "scale")}
    if store_fp16:
        out_d["q"] = x.astype(np.float16)
        out_d["scale"] = np.ones((*x.shape[:-1], 1), dtype=np.float16)
    else:
        # Scale is recomputed AFTER the slice and renormalise. Reusing the pre-slice scale looks
        # harmless -- codes still saturate at 127 -- but fidelity then degrades as the width
        # narrows (cosine 0.9989 at 2048, 0.886 at 128), which is enough to invert the sign of a
        # width's measured deficit. That is the failure this whole file exists to avoid.
        s = np.abs(x).max(axis=-1, keepdims=True).astype(np.float32) / 127.0
        s[s == 0] = 1.0
        # Clip before the int8 cast: np.round(200.).astype(np.int8) is -56, a silent sign flip on
        # the largest coordinate. Per-token absmax bounds the quotient at exactly 127 so this
        # cannot fire today, but the cast is one edit away from maximal, invisible corruption.
        out_d["q"] = np.clip(np.round(x / s), -127, 127).astype(np.int8)
        out_d["scale"] = s.astype(np.float16)
    np.savez(out, **out_d)
    return int(np.prod(x.shape[:-1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-model", default="nemotron-colembed-v2-8b")
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--out-model", default=None, help="default: <src-model>-t<width>")
    ap.add_argument("--fp16", action="store_true", help="store full precision instead of int8")
    a = ap.parse_args()
    out_model = a.out_model or f"{a.src_model}-t{a.width}"

    src_root = Path("data/index") / a.dataset / a.src_model / "image"
    dst_root = Path("data/index") / a.dataset / out_model / "image"
    subdirs = sorted(p for p in src_root.iterdir() if p.is_dir() and p.name.startswith("mv_"))
    if not subdirs:
        raise SystemExit(f"no mv_* cache dirs under {src_root}")

    total = 0
    for sd in subdirs:
        od = dst_root / sd.name
        od.mkdir(parents=True, exist_ok=True)
        shards = sorted(sd.glob("*.npz"))
        for sh in shards:
            total += truncate_shard(sh, od / sh.name, a.width, a.fp16)
        for extra in sd.glob("*.json"):
            shutil.copy2(extra, od / extra.name)
        print(f"  {sd.name}: {len(shards)} shard(s)")
    # query dumps are truncated the same way, or MaxSim would compare unequal widths
    for qz in (Path("data/index") / a.dataset / a.src_model).glob("_queries_*.npz"):
        z = np.load(qz, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        for k in d:
            if getattr(d[k], "ndim", 0) >= 2 and d[k].shape[-1] > a.width:
                v = d[k].astype(np.float32)[..., :a.width]
                v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
                d[k] = v.astype(np.float16)
        out_q = Path("data/index") / a.dataset / out_model / qz.name
        out_q.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_q, **d)
        print(f"  {qz.name} -> {out_q}")
    print(f"wrote {out_model}: {total} pages at width {a.width}")


if __name__ == "__main__":
    main()

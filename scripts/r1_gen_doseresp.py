"""Emit paper/tables/doseresp.tex: compression tolerance against usable width, within ONE checkpoint.

Why this table exists. ColEmbed is the only 4,096-dimensional checkpoint available, so the
"wide encoders tolerate more" claim otherwise rests on a single public model, with the 128-d
truncation adding a second NARROW point rather than a second wide one. Prefix-truncating the
same checkpoint to a ladder of widths turns two bins whose boundary is unknown into a
trajectory, and localises where tolerance is lost.

Each row is the SAME weights read at a different width: the cache is sliced and re-normalised
(scripts/r1_make_trunc_cache.py), which reproduces the d128 checkpoint's usable width exactly
at width 128, so the shortcut is validated rather than assumed. Binarization is applied WITHIN
each representation, so a deficit is that width's own tolerance and not a comparison across
widths of different quality.
"""
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

CE = "nemotron-colembed-v2-8b"
WIDTHS = [4096, 2048, 1024, 512, 256, 128]
# Usable width is READ FROM THE ARTIFACT, never hardcoded: scripts/r1_usable_width.py writes
# runs/r1_cert/usable_width.json keyed by model label. The earlier hardcoded table held the int8
# figures (40.1/50.2/59.1/66.7/...) while the shipped table is fp16 (40.0/50.1/59.0/66.5/...),
# so a regeneration would have silently swapped substrates.
USABLE_ARTIFACT = "runs/r1_cert/usable_width.json"


def ndcg(run_dir: str):
    for name in ("metrics.json", "summary.json", "result.json"):
        p = Path(run_dir) / name
        if p.exists():
            d = json.loads(p.read_text())
            for k in ("ndcg@10", "ndcg10", "ndcg_at_10"):
                if k in d:
                    return float(d[k])
            for v in d.values():
                if isinstance(v, dict):
                    for k in ("ndcg@10", "ndcg10"):
                        if k in v:
                            return float(v[k])
    return None


def model_for(w: int) -> str:
    # `-f<width>`: the FULL-PRECISION sliced ladder. The int8 `-t<width>` caches must not be used
    # here -- re-quantizing per width made the substrate the dominant variable, using 51 of 255
    # code levels at 2,048 and inverting that rung's deficit (see scripts/_c17_fp16_ladder.sh).
    return f"{CE}-f{w}"


def latest(model: str, method: str):
    pat = f"runs/*_{model}_vidore_v3_image_r1_all_s0_{method}"
    hits = sorted(glob.glob(pat))
    return hits[-1] if hits else None


def main() -> None:
    usable = {}
    ua = Path(USABLE_ARTIFACT)
    if ua.exists():
        for rec in json.loads(ua.read_text()).values():
            if str(rec.get("label", "")).startswith(f"{CE}-f"):
                usable[int(rec["d_nominal"])] = rec["usable_width_pct"]
    else:
        print(f"  {USABLE_ARTIFACT} missing -- run scripts/r1_usable_width.py first",
              file=sys.stderr)

    rows = []
    for w in WIDTHS:
        m = model_for(w)
        fd, bd = latest(m, "full"), latest(m, "bin")
        if not fd or not bd:
            print(f"  width {w}: missing run(s) for {m}", file=sys.stderr)
            continue
        f, b = ndcg(fd), ndcg(bd)
        if f is None or b is None:
            print(f"  width {w}: could not read ndcg", file=sys.stderr)
            continue
        rows.append((w, usable.get(w), f, b, f - b))

    lines = ["\\begin{tabular}{@{}rrrrr@{}}", "\\toprule",
             "Width $d$ & Usable width & Full & Binarized ($8\\times$) & Deficit \\\\",
             "\\midrule"]
    for w, u, f, b, d in rows:
        us = f"{u:.1f}\\%" if u is not None else "--"
        lines.append(f"{w} & {us} & {f:.3f} & {b:.3f} & ${d:+.3f}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if len(rows) != len(WIDTHS) or any(u is None for _, u, *_ in rows):
        missing = [w for w in WIDTHS if w not in {r[0] for r in rows}]
        raise SystemExit(
            f"refusing to write a partial ladder: {len(rows)}/{len(WIDTHS)} widths"
            + (f", missing {missing}" if missing else "")
            + ", and a table missing a rung reads as a complete monotone trajectory")
    Path("paper/tables/doseresp.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote paper/tables/doseresp.tex with {len(rows)} width(s)")


if __name__ == "__main__":
    main()

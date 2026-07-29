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
# usable width per truncation, measured on 200 pages of the int8 ViDoRe cache
# (runs/r1_cert/spectrum_trunc.json plus the sliced-cache measurements in data/logs/c13_width.log)
USABLE = {4096: 40.1, 2048: 50.2, 1024: 59.1, 512: 66.7, 256: 72.9, 128: 78.7}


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
    if w == 4096:
        return CE
    if w == 128:
        return f"{CE}-d128"      # the released truncation control, not a sliced cache
    return f"{CE}-t{w}"


def latest(model: str, method: str):
    pat = f"runs/*_{model}_vidore_v3_image_r1_all_s0_{method}"
    hits = sorted(glob.glob(pat))
    return hits[-1] if hits else None


def main() -> None:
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
        rows.append((w, USABLE.get(w), f, b, f - b))

    lines = ["\\begin{tabular}{@{}rrrrr@{}}", "\\toprule",
             "Width $d$ & Usable width & Full & Binarized ($8\\times$) & Deficit \\\\",
             "\\midrule"]
    for w, u, f, b, d in rows:
        us = f"{u:.1f}\\%" if u is not None else "--"
        lines.append(f"{w} & {us} & {f:.3f} & {b:.3f} & ${d:+.3f}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    Path("paper/tables/doseresp.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote paper/tables/doseresp.tex with {len(rows)} width(s)")


if __name__ == "__main__":
    main()

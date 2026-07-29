"""Fit-size / fit-page-identity ablation for RQ4: how little data does the eq-b fit need,
and does it matter *which* pages it sees?

Two sweeps, both on eq-3 (the certified default), all against the same full-precision
reference and the same non-inferiority test as the headline certificates (margin 0.01,
sign-flip permutation, 10^4 flips; scripts/r1_cert_tests.py):

  * fit-page identity: 1-page fits repeated over N redraws of *which* page is sampled
    (--fit-seed in scripts/r1_spectral.py), so the spread across seeds measures how much
    the recipe depends on the page you happen to pick.
  * fit size: 1, 2, 4, 8, 16, 200 pages at a fixed draw, reported in tokens as well as
    pages --- pages differ ~4x in token count between corpora, so tokens are the honest
    x-axis.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_fitsize_tests.py
"""

import json
import statistics as st
from pathlib import Path

from r1_cert_tests import noninferiority, per_query

CN = "colnomic-multimodal-7b"
CORPORA = {
    "czreg": (f"*{CN}*sujb_image_r1_all_s0_full", f"*{CN}*sujb_image_r1_all_s0_eq3{{tag}}"),
    "mmdocir": (f"*{CN}*mmdocir_image_r1_all_s0_full", f"*{CN}*mmdocir_image_r1_all_s0_eq3{{tag}}"),
    "wide19k": (f"*{CN}*vidore_v3_image_r1_all_s0_full", f"*{CN}*vidore_v3_image_r1_wide19k_s0_eq3{{tag}}"),
}
SEED_TAGS = [f"_fs1r{k}" for k in range(10)]
SIZE_TAGS = ["_fs1r0", "_fs2r0", "_fs4r0", "_fs8r0", "_fs16r0", ""]  # "" = the 200-page fit


def collect(full, pattern, tags):
    out = {}
    for t in tags:
        try:
            run_dir, meth = per_query(pattern.format(tag=t))
        except AssertionError:
            continue
        rec = noninferiority(full, meth)
        rec["ndcg10"] = st.mean(meth.values())
        rec["run_dir"] = Path(run_dir).name
        out[t or "_fs200r0"] = rec
    return out


def main():
    report = {}
    for cname, (fp, mp) in CORPORA.items():
        try:
            _, full = per_query(fp)
        except AssertionError:
            print(f"{cname}: no full-precision run, skipped")
            continue
        full_ndcg = st.mean(full.values())
        seeds = collect(full, mp, SEED_TAGS)
        sizes = collect(full, mp, SIZE_TAGS)
        report[cname] = {"full_ndcg10": full_ndcg, "by_fit_seed": seeds, "by_fit_size": sizes}

        print(f"\n=== {cname}  (full precision {full_ndcg:.4f}, n={len(full)} queries)")
        if seeds:
            v = [r["ndcg10"] for r in seeds.values()]
            ncert = sum(r["certified"] for r in seeds.values())
            print(f"  1-page fit over {len(v)} different pages: "
                  f"mean {st.mean(v):.4f}  min {min(v):.4f}  max {max(v):.4f}  "
                  f"range {max(v) - min(v):.4f}  certified {ncert}/{len(v)}")
        print(f"  {'fit':>10s} {'nDCG@10':>9s} {'deficit':>9s} {'p':>8s}  cert")
        for tag, r in sorted(sizes.items(), key=lambda kv: int(kv[0].split("fs")[1].split("r")[0])):
            pages = tag.split("fs")[1].split("r")[0]
            print(f"  {pages + 'p':>10s} {r['ndcg10']:9.4f} {r['mean_deficit']:+9.4f} "
                  f"{r['p']:8.4f}  {'YES' if r['certified'] else 'no'}")

    out = Path("runs/r1_cert")
    out.mkdir(parents=True, exist_ok=True)
    (out / "fitsize.json").write_text(json.dumps(report, indent=1))
    print(f"\n-> {out / 'fitsize.json'}")


if __name__ == "__main__":
    main()

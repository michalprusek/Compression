"""Print SÚJB run metrics + assemble the ViDoRe comparison. Usage:

    .venv/bin/python scripts/sujb_show.py            # all runs/*sujb* + matrix ref
    .venv/bin/python scripts/sujb_show.py --report   # also write runs/SUJB_REPORT.md
"""

import json
import sys
from pathlib import Path

from bench.paths import RUNS_DIR, dataset_dir

# ViDoRe v3 reference (our runs; see memory sujbot-benchmark-design)
VIDORE = {
    "qwen_image_macro": 0.585,
    "qwen_image_en": 0.599,
    "qwen_rerank_en": 0.653,      # +5.4 over qwen_image_en
    "colembed_image_macro": 0.636,
}


def _row(label, m):
    o = m["overall"]
    pl = m.get("per_language", {})
    cz = (pl.get("czech") or {}).get("ndcg@10")
    cp = (pl.get("czech_paraphrase") or {}).get("ndcg@10")
    return {
        "label": label,
        "overall_ndcg@10": o["ndcg@10"], "recall@10": o["recall@10"],
        "recall@5": o["recall@5"], "mrr@10": o["mrr@10"], "recall@1": o["recall@1"],
        "czech": cz, "czech_paraphrase": cp, "n": o["n_queries"],
    }


def collect():
    rows = []
    # precomputed matrix reference
    mp = dataset_dir("sujb") / "_release" / "matrix_metrics.json"
    if mp.exists():
        mm = json.loads(mp.read_text())
        rows.append(_row("MATRIX Qwen-VL image (production ref)", mm["similarity_matrix_vision.npz"]))
        rows.append(_row("MATRIX text-query x VL-page (hybrid ref)", mm["similarity_matrix_text.npz"]))
    # fresh runs
    for d in sorted(RUNS_DIR.glob("*sujb*")):
        rj = d / "results.json"
        if not rj.exists():
            continue
        meta = json.loads(rj.read_text())["meta"]
        m = json.loads(rj.read_text())["metrics"]
        tag = f"{meta.get('model','?')} / {meta.get('arm','?')}"
        if "rerank" in d.name:
            tag += " +RERANK"
        rows.append(_row(tag, m) | {"dir": d.name})
    return rows


def main():
    rows = collect()
    w = max(len(r["label"]) for r in rows)
    hdr = f"{'config':<{w}}  {'overall':>8} {'recall@10':>9} {'recall@5':>8} {'mrr@10':>7} {'czech':>6} {'cz_para':>7} {'n':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        cz = f"{r['czech']:.4f}" if r['czech'] is not None else "  -  "
        cp = f"{r['czech_paraphrase']:.4f}" if r['czech_paraphrase'] is not None else "  -  "
        print(f"{r['label']:<{w}}  {r['overall_ndcg@10']:>8.4f} {r['recall@10']:>9.4f} "
              f"{r['recall@5']:>8.4f} {r['mrr@10']:>7.4f} {cz:>6} {cp:>7} {r['n']:>5}")
    print("\nViDoRe v3 ref: Qwen image macro", VIDORE["qwen_image_macro"], "(EN", VIDORE["qwen_image_en"],
          "-> +rerank", VIDORE["qwen_rerank_en"], "= +5.4); ColEmbed image macro", VIDORE["colembed_image_macro"])

    if "--report" in sys.argv:
        (RUNS_DIR / "SUJB_REPORT.md").write_text(_report(rows))
        print("\nwrote", RUNS_DIR / "SUJB_REPORT.md")


def _report(rows):
    lines = ["# SÚJB (Czech legal) retrieval vs ViDoRe v3\n",
             "Corpus: 5 Czech nuclear-safety decrees, 517 pages; 1010 answerable synthetic queries",
             "(510 standard `czech` + 500 paraphrase `czech_paraphrase`), 1 gold page each.\n",
             "| config | overall nDCG@10 | recall@10 | recall@5 | MRR@10 | czech | czech_para | n |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        cz = f"{r['czech']:.4f}" if r['czech'] is not None else "-"
        cp = f"{r['czech_paraphrase']:.4f}" if r['czech_paraphrase'] is not None else "-"
        lines.append(f"| {r['label']} | {r['overall_ndcg@10']:.4f} | {r['recall@10']:.4f} | "
                     f"{r['recall@5']:.4f} | {r['mrr@10']:.4f} | {cz} | {cp} | {r['n']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

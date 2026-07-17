#!/usr/bin/env python
"""image+text cosine UNION as a higher-recall shortlist at fixed reranker budget d.

At a hard reranker depth cap d (latency), does fusing the image-cosine and text-cosine
rankings put MORE relevant pages into the top-d than image alone? If the two modalities
miss different pages, recall@d(fusion) > recall@d(image) for free (same d pairs reranked).

Both runs are scope=subset (per-query candidates from the same subset corpus), so RRF on
ranks is valid. Text run uses a different prompt (weaker text retrieval) — conservative.
"""

import json

import numpy as np
import pandas as pd

from bench.paths import RUNS_DIR
from bench.schema import load_qrels, load_queries, qrels_to_ranx_dict

IMG = "20260616-143915_qwen3-vl-embedding-8b_vidore_v3_image_subset_top1k"
TXT = "20260611-205500_qwen3-vl-embedding-8b_vidore_v3_text-provided_subset_mtebprompt"
DEPTHS = [5, 8, 10, 14, 15, 20]
RRF_C = 60
CAP = 100
DATASET = "vidore_v3"


def load_ranks(run, qset, cap=CAP):
    df = pd.read_parquet(RUNS_DIR / run / "run.parquet")
    df = df[df["query_uid"].isin(qset)]
    out = {}
    for q, g in df.groupby("query_uid", sort=False):
        out[q] = g.sort_values("rank")["doc_id"].head(cap).tolist()
    return out


def recall(shortlist, rel):
    n = sum(1 for v in rel.values() if v > 0)
    if not n:
        return None
    hit = sum(1 for d in shortlist if rel.get(d, 0) > 0)
    return hit / n


def rrf(a, b, c=RRF_C):
    sc = {}
    for r, d in enumerate(a, 1):
        sc[d] = sc.get(d, 0.0) + 1.0 / (c + r)
    for r, d in enumerate(b, 1):
        sc[d] = sc.get(d, 0.0) + 1.0 / (c + r)
    return [d for d, _ in sorted(sc.items(), key=lambda x: -x[1])]


def interleave(a, b):
    out, seen = [], set()
    for i in range(max(len(a), len(b))):
        for src in (a, b):
            if i < len(src) and src[i] not in seen:
                seen.add(src[i])
                out.append(src[i])
    return out


def main():
    qrels = qrels_to_ranx_dict(load_qrels(DATASET))
    en = set(load_queries(DATASET, ["english"])["query_uid"])
    img = load_ranks(IMG, en)
    txt = load_ranks(TXT, en)
    common = sorted(set(img) & set(txt) & set(qrels))
    print(f"common EN queries = {len(common)}  (img={len(img)} txt={len(txt)})\n")

    # standalone sanity: text vs image recall@10
    print("sanity recall@10:  image={:.3f}  text={:.3f}\n".format(
        np.mean([recall(img[q][:10], qrels[q]) for q in common]),
        np.mean([recall(txt[q][:10], qrels[q]) for q in common])))

    # union ceiling (full top-100 each)
    ceil = np.mean([recall(list(dict.fromkeys(img[q] + txt[q])), qrels[q]) for q in common])
    print(f"union ceiling recall (img100 ∪ txt100) = {ceil:.3f}\n")

    fused = {q: rrf(img[q], txt[q]) for q in common}
    inter = {q: interleave(img[q], txt[q]) for q in common}

    print(f"{'depth':>5} {'image-only':>12} {'text-only':>11} {'RRF-fusion':>12} {'interleave':>12}   Δ(RRF−img)")
    out = {}
    for d in DEPTHS:
        r_img = np.mean([recall(img[q][:d], qrels[q]) for q in common])
        r_txt = np.mean([recall(txt[q][:d], qrels[q]) for q in common])
        r_rrf = np.mean([recall(fused[q][:d], qrels[q]) for q in common])
        r_int = np.mean([recall(inter[q][:d], qrels[q]) for q in common])
        print(f"{d:>5} {r_img:>12.3f} {r_txt:>11.3f} {r_rrf:>12.3f} {r_int:>12.3f}   {r_rrf - r_img:+.3f}")
        out[f"d{d}"] = dict(image=round(float(r_img), 3), text=round(float(r_txt), 3),
                            rrf=round(float(r_rrf), 3), interleave=round(float(r_int), 3),
                            delta_rrf_img=round(float(r_rrf - r_img), 3))
    out["union_ceiling"] = round(float(ceil), 3)
    out["n_queries"] = len(common)
    (RUNS_DIR / "union_bench.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {RUNS_DIR/'union_bench.json'}")


if __name__ == "__main__":
    main()

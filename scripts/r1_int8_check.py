"""fp16/fp32-vs-int8 substrate check for the multi-vector cache (review W5).

The offline mvcomp engine scores documents from a per-token-vector SYMMETRIC int8 cache
(bench.retrieval.late_interaction._quantize: scale = max|x| / 127 per token vector, stored
fp16). This script quantifies how much that int8 substrate perturbs scores relative to the
un-quantized embedding, for BOTH scoring paths used in R1:

  - MaxSim (exact late interaction), and
  - MUVERA FDE single-vector approximation (FDEConfig reps=16, ksim=5, dproj=32) -- the
    concern being that int8 rounding can push a token across a SimHash hyperplane and flip
    its bucket, so a tiny per-token perturbation can move an FDE coordinate discontinuously.

Method: embed the FIRST ``--n-pages`` (default 120) SÚJB pages FRESH with nemotron-colembed
(GPU, cast to fp32, NO int8 round-trip), load all dumped SÚJB query multi-vectors, and score
the queries against those pages twice --- (a) fp32-direct and (b) int8-round-tripped pages
(quantize+dequantize with _quantize semantics) --- under MaxSim and under FDE. Reports, per
query: Spearman(a, b) over the page scores, top-10 set overlap, and the max rank flip of any
nDCG@10-relevant page (top-10 union + any gold page in the subset).

Success criterion: MaxSim Spearman > 0.999, FDE Spearman > 0.99.

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src:scripts .venv/bin/python \
        scripts/r1_int8_check.py --model nemotron-colembed-v2-8b --dataset vidore_v3 --n-pages 120
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load_query_dump(path: Path):
    """{uids, lens, flat(fp16)} -> ([uid...], [torch [Ti, D] fp32 ...]). Written by
    scripts/r1_dump_queries.py (padding rows already stripped there)."""
    import torch

    z = np.load(path, allow_pickle=True)
    flat = torch.from_numpy(z["flat"].astype(np.float32))
    mats = list(torch.split(flat, z["lens"].tolist()))
    return [str(u) for u in z["uids"]], mats


def int8_roundtrip(page):
    """Dequant(quant(page)) with the EXACT cache substrate semantics (bench.retrieval.
    late_interaction._quantize + CorpusCache's `q*scale` reconstruction, fp16 scale)."""
    import torch

    from bench.retrieval.late_interaction import _quantize

    q, scale = _quantize(page.detach().cpu().numpy().astype(np.float32))
    return torch.from_numpy(q.astype(np.float32) * scale.astype(np.float32))


def fde_scores(qmats, pages, cfg, device):
    """[nq, npages] FDE dot-product scores (qf @ df.T)."""
    import torch

    from bench.mvcomp.fde import fde_doc, fde_query

    qf = torch.stack([fde_query(q.to(device), cfg) for q in qmats])  # [nq, dim]
    df = torch.stack([fde_doc(p.to(device), cfg) for p in pages])  # [np, dim]
    return (qf @ df.T).cpu().numpy()


def per_query_spearman(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    from scipy.stats import spearmanr

    vals = []
    for i in range(A.shape[0]):
        r = spearmanr(A[i], B[i]).correlation
        if not np.isnan(r):
            vals.append(r)
    return np.array(vals)


def top_overlap(A: np.ndarray, B: np.ndarray, k: int = 10) -> np.ndarray:
    k = min(k, A.shape[1])
    ov = []
    for i in range(A.shape[0]):
        ta = set(np.argsort(-A[i])[:k].tolist())
        tb = set(np.argsort(-B[i])[:k].tolist())
        ov.append(len(ta & tb) / k)
    return np.array(ov)


def max_relevant_rank_flip(A: np.ndarray, B: np.ndarray, gold_cols, k: int = 10):
    """Max rank change of any nDCG@10-relevant page: pages in the top-k union of the two
    rankings, plus any gold page (from qrels) present in the page subset. Returns
    (max_flip, n_queries_with_gold_in_subset, mean_flip_over_topk_union)."""
    n_gold_q = 0
    worst = 0
    union_flips = []
    for i in range(A.shape[0]):
        ra = (-A[i]).argsort().argsort()  # page-position -> 0-based rank under A
        rb = (-B[i]).argsort().argsort()
        topk_union = set(np.argsort(-A[i])[:k].tolist()) | set(np.argsort(-B[i])[:k].tolist())
        golds = gold_cols.get(i, set())
        if golds:
            n_gold_q += 1
        relevant = topk_union | golds
        flips = [abs(int(ra[j]) - int(rb[j])) for j in relevant]
        if flips:
            worst = max(worst, max(flips))
            union_flips.append(max(abs(int(ra[j]) - int(rb[j])) for j in topk_union) if topk_union else 0)
    return worst, n_gold_q, float(np.mean(union_flips)) if union_flips else 0.0


def summarize(name, A, B, gold_cols, threshold):
    sp = per_query_spearman(A, B)
    ov = top_overlap(A, B, k=10)
    max_flip, n_gold_q, mean_topk_flip = max_relevant_rank_flip(A, B, gold_cols, k=10)
    below = int((sp < threshold).sum())
    return {
        "metric": name,
        "n_queries_scored": int(A.shape[0]),
        "n_queries_with_valid_spearman": int(len(sp)),
        "spearman_mean": float(np.mean(sp)),
        "spearman_median": float(np.median(sp)),
        "spearman_min": float(np.min(sp)),
        "spearman_p01": float(np.percentile(sp, 1)),
        "threshold": threshold,
        "n_queries_below_threshold": below,
        "pass_mean": bool(np.mean(sp) > threshold),
        "top10_overlap_mean": float(np.mean(ov)),
        "top10_overlap_min": float(np.min(ov)),
        "n_queries_with_gold_in_subset": n_gold_q,
        "max_relevant_rank_flip": int(max_flip),
        "mean_top10union_rank_flip": mean_topk_flip,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default="nemotron-colembed-v2-8b")
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--languages", default="czech,czech_paraphrase")
    ap.add_argument("--n-pages", type=int, default=120)
    ap.add_argument("--fde-reps", type=int, default=16)
    ap.add_argument("--fde-ksim", type=int, default=5)
    ap.add_argument("--fde-dproj", type=int, default=32)
    ap.add_argument("--maxsim-threshold", type=float, default=0.999)
    ap.add_argument("--fde-threshold", type=float, default=0.99)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()

    import torch

    from bench import paths
    from bench.adapters import build_adapter
    from bench.config import load_model_config
    from bench.mvcomp.fde import FDEConfig
    from bench.mvcomp.offline import _maxsim
    from bench.schema import load_corpus, load_qrels

    device = "cuda" if torch.cuda.is_available() else "cpu"
    langs = a.languages.split(",")
    cfg_name = load_model_config(a.model).name

    corpus = load_corpus(a.dataset)
    ds_dir = paths.dataset_dir(a.dataset)
    doc_ids = corpus["doc_id"].tolist()[: a.n_pages]
    img_paths = [str(ds_dir / p) for p in corpus["image_path"].tolist()[: a.n_pages]]

    # --- embed the first n pages FRESH, cast to fp32, strip padding (no int8 round-trip)
    adapter = build_adapter(load_model_config(a.model))
    out = adapter.embed_images(img_paths)
    pages_raw = list(out) if not isinstance(out, list) else out
    pages_fp32 = [p.detach().float().cpu() for p in pages_raw]
    pages_fp32 = [p[p.norm(dim=-1) > 1e-6] for p in pages_fp32]  # strip padding rows
    pages_i8 = [int8_roundtrip(p) for p in pages_fp32]
    tok_counts = [int(p.shape[0]) for p in pages_fp32]
    print(f"embedded {len(pages_fp32)} pages, dim={pages_fp32[0].shape[1]}, "
          f"tokens/page min/mean/max = {min(tok_counts)}/{np.mean(tok_counts):.0f}/{max(tok_counts)}")

    # --- quantization error diagnostics (per-token relative L2)
    rel_err = []
    for pf, pi in zip(pages_fp32, pages_i8):
        num = (pf - pi).norm(dim=-1)
        den = pf.norm(dim=-1).clamp_min(1e-9)
        rel_err.append((num / den).numpy())
    rel_err = np.concatenate(rel_err)
    print(f"per-token int8 relative-L2 error: mean={rel_err.mean():.4e} "
          f"p99={np.percentile(rel_err, 99):.4e} max={rel_err.max():.4e}")

    # --- queries (all dumped) + qrels (gold cols within the subset)
    qpath = paths.INDEX_DIR / a.dataset / cfg_name / f"_queries_{'-'.join(langs)}.npz"
    quids, qmats = load_query_dump(qpath)
    print(f"loaded {len(quids)} query multi-vectors from {qpath.name}")

    col_of = {d: j for j, d in enumerate(doc_ids)}
    qrels = load_qrels(a.dataset)
    gold_by_uid: dict[str, set] = {}
    for row in qrels.itertuples(index=False):
        if int(row.relevance) > 0 and row.doc_id in col_of:
            gold_by_uid.setdefault(str(row.query_uid), set()).add(col_of[row.doc_id])
    gold_cols = {i: gold_by_uid.get(u, set()) for i, u in enumerate(quids)}
    print(f"queries with a gold page inside the first {a.n_pages} pages: "
          f"{sum(1 for v in gold_cols.values() if v)}")

    # --- MaxSim scores (pure sum-of-max, no pad-floor; identical fn for a & b)
    dpages_fp32 = [p.to(device) for p in pages_fp32]
    dpages_i8 = [p.to(device) for p in pages_i8]
    ms_a = _maxsim(qmats, dpages_fp32, pad_floor=False).numpy()
    ms_b = _maxsim(qmats, dpages_i8, pad_floor=False).numpy()

    # --- binary (asymmetric fp-query x sign(doc)) scores: the reviewer's near-zero-
    # crossing concern -- sign(int8) vs sign(fp32) doc side, identical query side
    bin_a = _maxsim(qmats, [torch.sign(p) for p in dpages_fp32], pad_floor=False).numpy()
    bin_b = _maxsim(qmats, [torch.sign(p) for p in dpages_i8], pad_floor=False).numpy()

    # --- FDE scores
    fcfg = FDEConfig(reps=a.fde_reps, ksim=a.fde_ksim, dproj=a.fde_dproj)
    fde_a = fde_scores(qmats, pages_fp32, fcfg, device)
    fde_b = fde_scores(qmats, pages_i8, fcfg, device)

    results = {
        "model": cfg_name, "dataset": a.dataset, "n_pages": len(pages_fp32),
        "n_queries": len(quids), "dim": int(pages_fp32[0].shape[1]),
        "fde_config": {"reps": a.fde_reps, "ksim": a.fde_ksim, "dproj": a.fde_dproj,
                       "fde_dim": fcfg.dim(int(pages_fp32[0].shape[1]))},
        "int8_rel_l2_err": {"mean": float(rel_err.mean()),
                            "p99": float(np.percentile(rel_err, 99)),
                            "max": float(rel_err.max())},
        "maxsim": summarize("MaxSim", ms_a, ms_b, gold_cols, a.maxsim_threshold),
        "binary_asym": summarize("BinaryAsym", bin_a, bin_b, gold_cols, a.fde_threshold),
        "fde": summarize("FDE", fde_a, fde_b, gold_cols, a.fde_threshold),
    }
    print("\n===== RESULTS =====")
    print(json.dumps(results, indent=2))
    print("\n===== VERDICT =====")
    print(f"MaxSim Spearman mean={results['maxsim']['spearman_mean']:.6f} "
          f"(>{a.maxsim_threshold}? {results['maxsim']['pass_mean']}) "
          f"min={results['maxsim']['spearman_min']:.6f}")
    print(f"FDE    Spearman mean={results['fde']['spearman_mean']:.6f} "
          f"(>{a.fde_threshold}? {results['fde']['pass_mean']}) "
          f"min={results['fde']['spearman_min']:.6f}")
    print(f"BINARY Spearman mean={results['binary_asym']['spearman_mean']:.6f} "
          f"min={results['binary_asym']['spearman_min']:.6f} "
          f"top10-overlap={results['binary_asym']['top10_overlap_mean']:.3f}")

    out_json = Path(a.out_json) if a.out_json else paths.RUNS_DIR / "r1_int8_check.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()

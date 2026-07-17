#!/usr/bin/env python3
"""External-review follow-up analyses (2026-07). Run on kajman:
   cd /data/prusek/SUJBOT_benchmarks && PYTHONPATH=src .venv/bin/python scripts/r1_external_review.py

A) One-sided 95% upper bounds for the scale x compression slope (per-query unit),
   full ladder and >=8k sub-ladder, for the nine tab:interaction recipes;
   query-level test battery for ColEmbed pool50 on >=8k (the asymmetry fix).
B) CzReg paraphrase-subset analysis (std vs para) for CN/CE full + dense + rerank:
   does the domain flip survive on paraphrased queries (lexical-overlap objection)?
C) FDE mechanism: gold recovery@100/@20 of FDE-only candidate rankings per point/seed
   (quantifies candidate-window loss; explains collapse + seed bimodality).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from bench.mvcomp.knee import per_query_ndcg  # noqa: E402

RUNS = Path("runs")
CN = "colnomic-multimodal-7b"
CE = "nemotron-colembed-v2-8b"
CQ = "colqwen25-3b"
DEEP = [500, 2000, 8000, 19000, 39600, 75000, 150000]
SEEDS = ["s0", "s1", "s2"]
rng = np.random.default_rng(0)


def build_index():
    idx = {}
    for d in sorted(RUNS.glob("*_r1_*")):
        if not d.is_dir() or d.name.endswith(".INVALID"):
            continue
        mj = d / "meta.json"
        if not mj.exists() or not (d / "run.parquet").exists():
            continue
        m = json.loads(mj.read_text())
        key = (m.get("model"), m.get("dataset"), str(m.get("point")),
               m.get("seed"), m.get("method"), m.get("tag_suffix") or None)
        idx[key] = d
    return idx


IDX = build_index()
_CACHE = {}


def load_run(d: Path):
    import pandas as pd
    df = pd.read_parquet(d / "run.parquet")
    run = {}
    for r in df.itertuples(index=False):
        run.setdefault(r.query_uid, {})[r.doc_id] = float(r.score)
    qrels = json.loads((d / "qrels.json").read_text())
    return run, qrels


def pq(model, dataset, point, seed, method, tag=None):
    key = (model, dataset, str(point), seed, method, tag)
    if key in _CACHE:
        return _CACHE[key]
    d = IDX.get(key)
    if d is None:
        _CACHE[key] = None
        return None
    run, qrels = load_run(d)
    _CACHE[key] = per_query_ndcg(qrels, run)
    return _CACHE[key]


def seed_mean_pq(model, method, point):
    """per-query nDCG, mean over available seeds, vidore deep ladder."""
    per_seed = [pq(model, "vidore_v3", point, s, method) for s in SEEDS]
    per_seed = [p for p in per_seed if p]
    if not per_seed:
        return None
    qs = set(per_seed[0])
    return {q: float(np.mean([p[q] for p in per_seed])) for q in qs}


# ------------------------------------------------ A: slope upper bounds
def per_query_slopes(model, method, points):
    full = {p: seed_mean_pq(model, "full", p) for p in points}
    meth = {p: seed_mean_pq(model, method, p) for p in points}
    pts = [p for p in points if full[p] and meth[p]]
    if len(pts) < 3:
        return None, pts
    queries = sorted(set.intersection(*[set(full[p]) for p in pts]))
    x = np.log2(np.array(pts, dtype=float))
    xc = x - x.mean()
    slopes = []
    for q in queries:
        y = np.array([full[p][q] - meth[p][q] for p in pts])
        slopes.append(float((xc @ y) / (xc @ xc)))
    return np.array(slopes), pts


def upper_bound_report(slopes, pts, label):
    from scipy import stats
    n = len(slopes)
    mean, sd = slopes.mean(), slopes.std(ddof=1)
    t_up = mean + stats.t.ppf(0.95, n - 1) * sd / np.sqrt(n)
    boot = np.array([rng.choice(slopes, n, replace=True).mean() for _ in range(10000)])
    b_up = np.percentile(boot, 95)
    doublings = np.log2(pts[-1] / pts[0])
    print(f"  {label}: n={n} pts={pts[0]}..{pts[-1]} ({doublings:.1f} doublings) "
          f"mean={mean:+.5f} t-upper95={t_up:+.5f} boot-upper95={b_up:+.5f} "
          f"worst-case@t-upper={t_up*doublings:+.4f} nDCG pts")
    return t_up * doublings


RECIPES = [(CN, "bin"), (CN, "pca64"), (CN, "pcapq64m32"), (CN, "pool50"),
           (CN, "stack-pool50-pca64-m16"), (CE, "bin"), (CE, "pcapq256m64"),
           (CE, "pool50"), (CQ, "bin")]

print("== A) slope one-sided 95% upper bounds (per-query unit) ==")
worst = {"full": [], "ge8k": []}
for model, method in RECIPES:
    print(f"{model} / {method}")
    for rng_name, pts_in in [("full", DEEP), ("ge8k", [p for p in DEEP if p >= 8000])]:
        slopes, pts = per_query_slopes(model, method, pts_in)
        if slopes is None:
            print(f"  {rng_name}: <3 points, skipped")
            continue
        w = upper_bound_report(slopes, pts, rng_name)
        worst[rng_name].append(w)
print(f"MAX worst-case over recipes: full={max(worst['full']):+.4f}, "
      f">=8k={max(worst['ge8k']):+.4f} nDCG pts")

print("\n== A2) ColEmbed pool50 >=8k query-level battery ==")
from scipy import stats  # noqa: E402
slopes, pts = per_query_slopes(CE, "pool50", [p for p in DEEP if p >= 8000])
if slopes is not None:
    t_p = stats.ttest_1samp(slopes, 0).pvalue
    w_p = stats.wilcoxon(slopes[slopes != 0]).pvalue if (slopes != 0).any() else 1.0
    npos, nneg = int((slopes > 1e-12).sum()), int((slopes < -1e-12).sum())
    s_p = stats.binomtest(npos, npos + nneg).pvalue if npos + nneg else 1.0
    print(f"  n={len(slopes)} mean={slopes.mean():+.5f} t p={t_p:.3f} "
          f"Wilcoxon p={w_p:.3f} sign {npos}+/{nneg}-/{len(slopes)-npos-nneg}0 p={s_p:.3f}")
# same for ColNomic pool50 >=8k for completeness
slopes, pts = per_query_slopes(CN, "pool50", [p for p in DEEP if p >= 8000])
if slopes is not None:
    t_p = stats.ttest_1samp(slopes, 0).pvalue
    print(f"  (CN pool50 >=8k: n={len(slopes)} mean={slopes.mean():+.5f} t p={t_p:.3f})")

# ------------------------------------------------ B: CzReg paraphrase subsets
print("\n== B) CzReg std vs paraphrase subsets ==")


def czreg_pq(model, method, tag=None):
    return pq(model, "sujb", "all", "s0", method, tag)


def find_named_run(substrs):
    """Non-r1 run dirs by name substring (for the June dense/rerank runs)."""
    for d in sorted(RUNS.iterdir(), reverse=True):
        if not d.is_dir() or d.name.endswith(".INVALID"):
            continue
        if all(s in d.name for s in substrs) and (d / "run.parquet").exists() \
           and (d / "qrels.json").exists():
            return d
    return None


def pq_of_dir(d):
    run, qrels = load_run(d)
    return per_query_ndcg(qrels, run)


arms = {"CN full": czreg_pq(CN, "full"), "CE full": czreg_pq(CE, "full")}
for label, subs in [("dense", ["qwen3-vl-embedding-8b_sujb"]),
                    ("dense+rerank", ["rerank", "sujb"])]:
    d = find_named_run(subs)
    print(f"  ({label} run dir: {d.name if d else 'NOT FOUND'})")
    if d:
        arms[label] = pq_of_dir(d)

for name, p in arms.items():
    if not p:
        print(f"  {name}: MISSING")
        continue
    std = [v for q, v in p.items() if "/std_" in q]
    par = [v for q, v in p.items() if "/para_" in q]
    print(f"  {name}: overall={np.mean(list(p.values())):.4f} "
          f"std={np.mean(std):.4f} (n={len(std)}) para={np.mean(par):.4f} (n={len(par)})")


def paired_perm(pa, pb, subset):
    qs = [q for q in pa if q in pb and subset in q]
    d = np.array([pa[q] - pb[q] for q in qs])
    obs = d.mean()
    flips = rng.choice([-1, 1], size=(10000, len(d)))
    perm = (flips * d).mean(axis=1)
    p = float((np.abs(perm) >= abs(obs)).mean())
    return obs, p, len(qs)


for a, b in [("CN full", "CE full"), ("CN full", "dense+rerank")]:
    if arms.get(a) and arms.get(b):
        obs, p, n = paired_perm(arms[a], arms[b], "/para_")
        print(f"  para subset: {a} - {b} = {obs:+.4f} (perm p={p:.4f}, n={n})")
        obs, p, n = paired_perm(arms[a], arms[b], "/std_")
        print(f"  std  subset: {a} - {b} = {obs:+.4f} (perm p={p:.4f}, n={n})")

# ------------------------------------------------ C: FDE gold recovery
print("\n== C) FDE-only gold recovery in top-100/top-20 (candidate window) ==")
for model, fde in [(CE, "fde-r16k5p64"), (CN, "fde-r8k4p0")]:
    print(f"{model} / {fde}")
    for point in [500, 2000, 8000, 19000, 150000]:
        row = []
        for seed in SEEDS:
            d = IDX.get((model, "vidore_v3", str(point), seed, fde, None))
            if d is None:
                continue
            run, qrels = load_run(d)
            in100 = in20 = tot = 0
            for quid, golds in qrels.items():
                ranked = sorted(run.get(quid, {}), key=run[quid].get, reverse=True)
                top100, top20 = set(ranked[:100]), set(ranked[:20])
                for g in golds:
                    tot += 1
                    in100 += g in top100
                    in20 += g in top20
            row.append(f"{seed}: rec@100={in100/tot:.3f} rec@20={in20/tot:.3f}")
        if row:
            print(f"  {point:>6}: " + " | ".join(row))
print("done")

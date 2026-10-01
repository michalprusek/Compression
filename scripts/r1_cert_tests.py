"""Archive the R1 certification evidence as JSON: one record per (corpus, method)
non-inferiority test (margin 0.01, sign-flip permutation of margin-shifted paired
per-query differences, p = (hits + 1) / (n_perm + 1); 10^4 flips by default, BENCH_CERT_NPERM overrides and the archived
battery was built at 10^5) plus deep-ladder scale-interaction slopes
(per-query OLS on log2 size, Student-t Upper95, within-query permutation p) for the
new operators. Written to runs/r1_cert/*.json so certificates cited in the paper are
reproducible artifacts, not transcript lore.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_cert_tests.py
"""

import glob
import json
import os
from pathlib import Path

import numpy as np


class AmbiguousRunPattern(RuntimeError):
    """A glob matched two different configurations, not re-runs of one.

    Its own type, because `main` catches AssertionError to mean "no such run" and skips. That
    handler used to swallow this guard too, turning the one error the guard exists to raise
    into a silent skip labelled "no full-precision run" -- and every silent skip shrinks the
    battery, which LOOSENS the Bonferroni threshold for every test that remains. The guard and
    the skip must not share an exception type.
    """


def per_query(pattern):
    import pandas as pd
    from ranx import Qrels, Run, evaluate

    hits = sorted(glob.glob(f"runs/{pattern}"))
    assert hits, pattern
    # Run dirs are "<timestamp>_<model>_<dataset>_<arm>_r1_<point>_<seed>_<method>", so two
    # hits that differ ONLY in timestamp are the same configuration re-run and taking the
    # newest is right. Two hits differing anywhere else mean the pattern was too loose and
    # hits[-1] is picking a neighbour by recency -- e.g. "*nemotron-colembed-v2-8b*" also
    # matches the -d128 and -fp16 dirs, so a "ColEmbed" number silently became an fp16 one.
    # Fail loudly instead: a wrong run dir produces a plausible number, not an error.
    configs = {h.split("_", 1)[1] for h in map(os.path.basename, hits)}
    if len(configs) != 1:
        raise AmbiguousRunPattern(
            f"pattern {pattern!r} matched {len(configs)} different configurations, not just "
            f"re-runs of one: {sorted(configs)}. Anchor the model as _<model>_."
        )
    d = hits[-1]
    df = pd.read_parquet(f"{d}/run.parquet")
    qrels = json.load(open(f"{d}/qrels.json"))
    rd = {}
    for q, g in df.groupby("query_uid"):
        rd[str(q)] = dict(zip(g.doc_id.astype(str), g.score))
    # Ties among byte-identical duplicate pages are broken by doc_id (bench.eval.ties), not by
    # whatever order torch.topk and ranx's unstable sort happened to leave them in (audit F1).
    from bench.eval.ties import deterministic_run
    rd = deterministic_run(rd)
    q = Qrels({k: {dk: int(dv) for dk, dv in v.items()} for k, v in qrels.items()})
    run = Run(rd)
    evaluate(q, run, "ndcg@10", return_mean=False)
    # Keyed by query id from ranx itself, not by zipping rd.keys() with a flat array: the zip
    # relied on ranx and the groupby sorting query ids identically (audit F5).
    return d, {str(k): float(v) for k, v in dict(run.scores["ndcg@10"]).items()}


def perm_p(hits, n_perm):
    """Monte-Carlo permutation p-value, (hits + 1) / (n_perm + 1) (Phipson & Smyth 2010).

    The observed labelling is itself one of the equally likely sign patterns, so it is counted
    in both the numerator and the denominator. The earlier estimator, max(hits / n_perm,
    1 / n_perm), is anti-conservative: it maps hits = 0 and hits = 1 to the same p and, at the
    Bonferroni threshold 0.05/344 with 10^5 flips, certified a cell with 14 hits that the exact
    estimator refuses. Every permutation p in the study goes through this one function.
    """
    return (int(hits) + 1) / (int(n_perm) + 1)


def signflip_hits(dd, margin, n_perm, seed=0, chunk=10_000):
    """Number of sign patterns whose mean is <= the observed margin-shifted mean.

    Draws exactly the stream `np.random.default_rng(seed).choice([-1, 1], size=(n_perm, n))`
    would, in row chunks (numpy's bounded-integer stream is row-order invariant; pinned by
    tests/test_cert_spec.py), so the counts match the battery built with the one-shot matrix
    while holding 10^5 x 2,419 flips as int8 chunks instead of a 1.9 GB int64 array.
    """
    sh = np.asarray(dd, dtype=float) - margin
    a, obs = np.abs(sh), sh.mean()
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < n_perm:
        c = min(chunk, n_perm - done)
        f = rng.choice(np.array([-1, 1], dtype=np.int8), size=(c, len(sh)))
        hits += int(((f * a).mean(axis=1) <= obs).sum())
        done += c
    return hits


def noninferiority(full, method, margin=0.01, n_perm=None, seed=0):
    # Resolution matters at the tail: with B flips a floored p is bounded above by roughly 3/B,
    # so B = 1e4 gives 3e-4 against a Bonferroni threshold of 0.05/107 = 4.7e-4 -- it clears,
    # but only just. BENCH_CERT_NPERM raises B so the floor is an order of magnitude clear.
    if n_perm is None:
        n_perm = int(os.environ.get("BENCH_CERT_NPERM", 10_000))
    cm = sorted(set(full) & set(method))
    # Degenerate pairings must never certify. With no overlapping query ids the mean of an empty
    # array is NaN, every comparison against it is False, `p` falls to the 1/n_perm floor and the
    # function returns certified=True -- the strongest possible verdict from no evidence at all.
    # That is reachable in normal operation: the wide19k point alias pairs a full run written by
    # r1_grid against a method run written by r1_spectral, and two scripts' query dumps are not
    # guaranteed to carry identical uid sets. A floor of 30 is far below any real set here
    # (the smallest is 1,658) while still refusing a pairing that has silently collapsed.
    # bench.mvcomp.knee.noninferiority has always had this guard; this copy did not.
    MIN_N = 30
    if len(cm) < MIN_N:
        return {"n": len(cm), "mean_deficit": float("nan"), "margin": margin,
                "p": 1.0, "certified": False,
                "refused": f"only {len(cm)} paired queries, need {MIN_N}"}
    dd = np.array([full[u] - method[u] for u in cm])
    hits = signflip_hits(dd, margin, n_perm, seed=seed)
    p = perm_p(hits, n_perm)
    # `hits` and `n_perm` are stored so every p in the artifact can be re-derived under any
    # estimator; the old floored p threw the count away at hits in {0, 1}.
    return {"n": len(cm), "mean_deficit": float(dd.mean()), "margin": margin,
            "hits": hits, "n_perm": n_perm, "p": p, "certified": bool(p < 0.05)}


# How many distractor draws each deep-ladder point carries. Points to 19k were run with three;
# everything beyond with one, because redrawing at 150k means re-embedding the whole pool. The seed
# count is therefore a property of the POINT, not of the ladder, and a slope fit across the full
# span averages three seeds at the short points and one at the long ones. Hard-coding a single
# tuple (the old signature) is why only the 500--19k recipes could be fit before: asking for s1 at
# 150k raises in per_query's `assert hits`, so the six longer-span rows of Table 4 had no path.
DEEP_SEEDS = {500: ("s0", "s1", "s2"), 2000: ("s0", "s1", "s2"), 8000: ("s0", "s1", "s2"),
              19000: ("s0", "s1", "s2"), 39600: ("s0",), 75000: ("s0",), 150000: ("s0",)}

# The nine deep-ladder recipes of the scale-by-compression table. The span is dictated by how far
# each model's ladder was actually run -- ColNomic to 150k, ColEmbed to 40k, ColQwen to 19k -- and
# is never chosen per recipe, so no row is fit over a range it was not measured on.
_TO150K = (500, 2000, 8000, 19000, 39600, 75000, 150000)
_TO40K = (500, 2000, 8000, 19000, 39600)
_TO19K = (500, 2000, 8000, 19000)

# (key, display model, model slug, method slug, display method, ratio, points, shown-in-table)
DEEP_RECIPES = [
    ("cn/bin", "ColNomic", "colnomic-multimodal-7b", "bin", "binary", "8", _TO150K, True),
    ("cn/pool50", "ColNomic", "colnomic-multimodal-7b", "pool50", "pool50", "2", _TO150K, True),
    ("ce/bin", "ColEmbed", "nemotron-colembed-v2-8b", "bin", "binary", "8", _TO40K, True),
    ("ce/pcapq256m64", "ColEmbed", "nemotron-colembed-v2-8b", "pcapq256m64",
     r"PCA-256$\to$PQ-64", "62", _TO40K, True),
    ("cq/bin", "ColQwen", "colqwen25-3b", "bin", "binary", "8", _TO19K, True),
    ("cn/eq3", "ColNomic", "colnomic-multimodal-7b", "eq3", "EigQ-3", "2.7", _TO19K, False),
    ("cn/xb2", "ColNomic", "colnomic-multimodal-7b", "xb2", "xb2", "4", _TO19K, False),
    ("cn/stack14x", "ColNomic", "colnomic-multimodal-7b", "stack-pool50-pca64-m16",
     r"pool50$\to$PCA-64$\to$PQ-16", "14", _TO150K, False),
    ("ce/pool50", "ColEmbed", "nemotron-colembed-v2-8b", "pool50", "pool50", "2", _TO40K, False),
]


def ladder_slopes(model, method, points=(500, 2000, 8000, 19000), seeds=("s0", "s1", "s2")):
    """Per-query OLS slope of paired degradation on log2 size over seed-mean
    trajectories; mean slope, Student-t one-sided 95% upper bound, within-query
    permutation p (size labels shuffled per query, two-sided).

    ``seeds`` is either a tuple (the same seeds at every point) or a dict keyed by point, for
    ladders whose long end was run once -- see DEEP_SEEDS.
    """
    from scipy import stats

    per_point, run_dirs = {}, []
    for pt in points:
        fs, ms = [], []
        for s in (seeds[pt] if isinstance(seeds, dict) else seeds):
            fd, f = per_query(f"*_{model}_vidore_v3_image_r1_{pt}_{s}_full")
            md, m = per_query(f"*_{model}_vidore_v3_image_r1_{pt}_{s}_{method}")
            run_dirs += [os.path.basename(fd), os.path.basename(md)]
            fs.append(f)
            ms.append(m)
        uids = sorted(set(fs[0]) & set(ms[0]))
        per_point[pt] = {u: np.mean([f[u] for f in fs]) - np.mean([m[u] for m in ms])
                         for u in uids}
    uids = sorted(set.intersection(*(set(v) for v in per_point.values())))
    x = np.log2(np.array(points, dtype=float))
    xc = x - x.mean()
    y = np.array([[per_point[pt][u] for pt in points] for u in uids])  # [nq, npts]
    slopes = (y * xc).sum(axis=1) / (xc ** 2).sum()
    n = len(slopes)
    mean, se = float(slopes.mean()), float(slopes.std(ddof=1) / np.sqrt(n))
    upper95 = mean + float(stats.t.ppf(0.95, n - 1)) * se
    rng = np.random.default_rng(0)
    obs = mean
    perm = np.empty(10_000)
    for i in range(10_000):
        yp = np.take_along_axis(y, rng.permuted(np.tile(np.arange(len(points)), (n, 1)), axis=1), axis=1)
        perm[i] = ((yp * xc).sum(axis=1) / (xc ** 2).sum()).mean()
    p = perm_p(int((np.abs(perm) >= abs(obs)).sum()), len(perm))
    t_p = float(stats.ttest_1samp(slopes, 0.0).pvalue)
    w_p = float(stats.wilcoxon(slopes).pvalue)
    return {"n_queries": n, "slope": mean, "upper95": upper95, "perm_p": p,
            "t_p": t_p, "wilcoxon_p": w_p,
            "model": model, "method": method, "points": list(points),
            "run_dirs": sorted(set(run_dirs))}


# The wide tier's 19,252-page anchor carries two different point labels depending on which
# script produced the run: r1_grid writes "all", r1_spectral writes "wide19k". They are the
# same 19,252 pages and the same 2,419 queries, which is why the certification battery already
# compares a wide19k method against an "all" full run. Hence (full_label, method_label, size)
# triples rather than one label per point.
WIDE_GRID = (("all", "all", 19252), ("wide40k", "wide40k", 39647), ("wide150k", "wide150k", 150253))
WIDE_SPECTRAL = (("all", "wide19k", 19252),) + WIDE_GRID[1:]          # eq-family on ColNomic
WIDE_CQ = (("wide19k", "wide19k", 19252),) + WIDE_GRID[1:]            # ColQwen has no "all" run

# The NESTED single-pool ladder (scripts/_c8_nested_ladder.sh). WIDE_GRID's middle point adds
# the whole of MMDocIR while its top point adds the whole distractor pool, so a slope fit across
# it varies the distractor SOURCE as well as the page count. These four points all draw from
# r1_distractors at dist_seed 0, where build_ext_indices takes a prefix, so each is a strict
# subset of the next: 19,252 c 39,252 c 75,252 c 150,253. Only the number of pages changes.
NEST = (("all", "all", 19252), ("wideR39k", "wideR39k", 39252),
        ("wideR75k", "wideR75k", 75252), ("wide150k", "wide150k", 150253))
NEST_SPECTRAL = (("all", "wide19k", 19252),) + NEST[1:]
NEST_CQ = (("wide19k", "wide19k", 19252),) + NEST[1:]


def wide_slopes(model, method, points=WIDE_GRID, seed="s0"):
    """The same drift slope as ``ladder_slopes``, fit on the HIGH-POWER tier.

    Why a second estimator rather than more seeds on the deep ladder. The ceiling the paper
    reports is ``upper95(slope) x doublings``, and ``upper95`` is a Student-t bound over
    per-query slopes, so it scales as 1/sqrt(n_queries). The deep ladder carries 92 queries
    -- the ladder manifest keeps only queries whose golds fit inside the 500-page point, and
    that floor cannot be raised without breaking nesting. The wide tier carries all 2,419,
    so the same bound is roughly sqrt(2419/92) ~ 5x tighter on identical data.

    Extra ladder seeds cannot substitute. Each deep point already averages s0/s1/s2 before
    the slope is taken, so more seeds shrink within-query noise but never raise n, which is
    what the t bound divides by. On the MIXED tier there are also no seeds to add: wide40k is
    vidore ∪ the whole of MMDocIR and wide150k is vidore ∪ the whole distractor pool, so each
    is a census of its page pool rather than a draw from it -- resampling returns the same
    pages in a different order and nDCG@10 does not depend on page order.

    That census argument does NOT extend to the NESTED rungs. wideR39k and wideR75k are the
    first 20,000 and 56,000 rows of a 131,001-page pool, i.e. deterministic prefixes at
    dist_seed 0 -- one draw of many, and resampleable (r1_ext_point --dist-seed). Their
    single seed rests on a different argument: nesting makes the page count the only thing
    that varies across the rungs, which is what a slope in log2(size) needs.

    The price is a shorter span: 19,252 -> 150,253 is 2.96 doublings. Note which span belongs
    to which fit -- ladder_slopes' own default points (500..19,000) span only 5.25 doublings;
    the 8.23 the paper multiplies by is the 500 -> 150,253 range its extended-point rows are
    fit over, not the default. Against the deep
    ladder's, so this bounds drift over an order of magnitude of growth (the range
    Sec. production actually makes a recommendation about) rather than over the full sweep.
    Report both; neither replaces the other.

    One seed by construction, hence ``seed='s0'``: see the census argument above."""
    from scipy import stats

    labels = [ml for _, ml, _ in points]
    sizes = [n for _, _, n in points]
    per_point = {}
    for flab, lab, _ in points:
        # Anchor the model between underscores. With the ladder_slopes-style `*{model}*`
        # pattern, "nemotron-colembed-v2-8b" also matches the -d128 and -fp16 run dirs,
        # and per_query takes hits[-1] -- the newest -- so the 19,252-page anchor silently
        # became the fp16 run while 40k/150k stayed int8, fitting a slope across two
        # substrates. ladder_slopes only ever ran on ColNomic, whose name nothing extends,
        # which is why this stayed latent until the truncation and fp16 variants existed.
        _, f = per_query(f"*_{model}_vidore_v3_image_r1_{flab}_{seed}_full")
        _, m = per_query(f"*_{model}_vidore_v3_image_r1_{lab}_{seed}_{method}")
        uids = sorted(set(f) & set(m))
        per_point[lab] = {u: f[u] - m[u] for u in uids}

    uids = sorted(set.intersection(*(set(v) for v in per_point.values())))
    x = np.log2(np.array(sizes, dtype=float))
    xc = x - x.mean()
    y = np.array([[per_point[lab][u] for lab in labels] for u in uids])
    slopes = (y * xc).sum(axis=1) / (xc ** 2).sum()
    n = len(slopes)
    mean, se = float(slopes.mean()), float(slopes.std(ddof=1) / np.sqrt(n))
    upper95 = mean + float(stats.t.ppf(0.95, n - 1)) * se
    doublings = float(x.max() - x.min())
    return {"n_queries": n, "slope": mean, "upper95": upper95,
            "doublings": doublings, "ceiling_ndcg": upper95 * doublings,
            "t_p": float(stats.ttest_1samp(slopes, 0.0).pvalue),
            "wilcoxon_p": float(stats.wilcoxon(slopes).pvalue),
            "points": labels, "sizes": sizes}


def battery_corpora():
    """The 344-test family: {cell prefix: (full glob, method glob template[, methods])}."""
    cn = "colnomic-multimodal-7b"
    ce, cq, cp = "nemotron-colembed-v2-8b", "colqwen25-3b", "colpali-v1.3"
    d128 = "nemotron-colembed-v2-8b-d128"
    # The second natively wide checkpoint (3,072-d, Llama-3.2 behind a SigLIP2 tower). Its
    # -fp16 twin is deliberately NOT here: like ColEmbed's, the substrate comparison belongs
    # in external_baseline.json, not in the Bonferroni family, because it asks whether the
    # cache changes a verdict rather than whether a recipe is safe to ship.
    nr = "nemoret-colembed-3b-v1"
    # (full-run glob, method-run glob template[, method list]). Each entry certifies a method
    # against the SAME checkpoint's own full-precision index at the SAME corpus size, which is
    # the only comparison the deficits in this study are ever asked to support.
    # uq2/uq3 (2026-09-05): the unrotated scalar-quantization control, ColNomic only, priced in
    # PREREGISTRATION_tomoro_RULE.md together with the Tomoro cells.
    DEFAULT_METHODS = ["eq1", "eq2", "eq3", "xb2", "pool50", "rq2", "rq3", "uq2", "uq3"]
    # The 2026-07 checkpoints (ColPali = 3rd model family, d128 = truncation control) and the
    # ladder extensions run a different operator set than ColNomic's, so they carry their own
    # method lists; the classic grid names would silently no-op through the AssertionError skip.
    NEW_METHODS = ["eq1", "eq2", "eq3", "ss8", "ss16", "ss32", "bin", "pool50", "pcapq64m16"]
    WIDE_CE_METHODS = ["bin", "pcapq256m64", "stack-pool50-pca256-m64"]
    WIDE_CQ_METHODS = ["bin", "pool50", "pcapq64m16"]
    # PCA-384 is exactly 8x at d=3072 -- the ratio at which ColEmbed's binarization certifies
    # -- so this encoder carries both operators at a matched budget, which no other row does.
    NR_METHODS = ["eq1", "eq2", "eq3", "ss8", "ss16", "ss32", "bin", "pool50", "pca384",
                  "pcapq256m64", "stack-pool50-pca256-m64"]
    NR_WIDE_METHODS = ["bin", "pca384", "pcapq256m64", "stack-pool50-pca256-m64", "pool50"]
    # The two checkpoints from the C19 campaign (2026-09-03). 4b-v2 mirrors NemoRet's lists
    # with PCA-320 as its byte-matched partner for 8x binarization (2560/8); ColModernVBERT is
    # a 128-d encoder and carries the narrow list ColPali and the truncation control carry.
    c4b, cmvb = "nemotron-colembed-v2-4b", "colmodernvbert"
    # C24: the fourth narrow family (SmolVLM / Idefics3). Its family is FIXED in
    # runs/r1_cert/PREREGISTRATION_colsmol_RULE.md: the nine ViDoRe cells every narrow encoder
    # gets, and FIVE slide cells (not SLIDES_NARROW's eleven), so that the battery stops at 276
    # and no existing corrected certificate demotes by family growth. MMDocIR is deliberately
    # absent for the same reason.
    cs = "colsmol-500m"
    SLIDES_CS = ["bin", "eq3", "pool50", "pool33", "pool25"]
    # C27 (2026-09-05): the two 320-d TomoroAI heads on the Qwen3-VL backbones; family fixed in
    # PREREGISTRATION_tomoro_RULE.md (nine ViDoRe cells, five slide cells each, MMDocIR out).
    ts8, ts4 = "tomoro-colqwen3-8b", "tomoro-colqwen3-4b"
    # C33 (2026-09-06): ColNomic 3B, the size sibling; family fixed in PREREGISTRATION_colnomic3b_RULE.md
    # (nine ViDoRe cells + five slide cells, MMDocIR out), battery 308 -> 322.
    cn3b = "colnomic-multimodal-3b"
    TS_METHODS = ["eq1", "eq2", "eq3", "ss8", "ss16", "ss32", "bin", "pool50", "pcapq128m32"]
    C4B_METHODS = ["eq1", "eq2", "eq3", "ss8", "ss16", "ss32", "bin", "pool50", "pca320",
                   "pcapq256m64", "stack-pool50-pca256-m64"]
    C4B_WIDE_METHODS = ["bin", "pca320", "pcapq256m64", "stack-pool50-pca256-m64", "pool50"]
    # The third corpus (REAL-MM-RAG slides, C20). Family FIXED IN ADVANCE in
    # runs/r1_cert/PREREGISTRATION_slides_corpus.md, so the Bonferroni denominator was decided
    # before any p-value existed and cannot have been trimmed to flatter a result. ColEmbed's
    # slides index is the -sdpa config (see configs/models/nemotron-colembed-v2-8b-sdpa.yaml):
    # its published flash-attention environment no longer exists, and the two differ by about
    # as much as int8 quantization (runs/r1_cert/env_equivalence_colembed8b.json).
    ces = "nemotron-colembed-v2-8b-sdpa"
    def _slides_wide(pca): return ["bin", "pool50", "pool33", "pool25", pca, "pcapq256m64",
                                   "stack-pool50-pca256-m64", "eq1", "eq2", "eq3", "ss8", "ss16", "ss32"]
    SLIDES_NARROW = ["eq1", "eq2", "eq3", "ss8", "ss16", "ss32", "bin", "pool50", "pool33",
                     "pool25", "pcapq64m16"]
    # C36 (2026-09-07): residual quantization, the sixth operator. The family is FIXED in
    # runs/r1_cert/PREREGISTRATION_resq.md at TWO cells per released checkpoint on ViDoRe at
    # 19k -- 22 in all, battery 322 -> 344 -- and the pre-registration names in advance the two
    # certificates that costs (ce-mmdocir/bin and nr-mmdocir/bin, both p = 1.500e-4, corrected
    # -> nominal). Appended per cell rather than added to the shared method lists, because those
    # lists are reused by MMDocIR and slides cells where ResQ was never run.
    RESQ = ["resq2", "resq1"]
    POOL_METHODS = ["pool50", "pool33", "pool25", "pool12",
                    "pool50-50-50-50-50-50-50-50-50-50-50-50"]
    corpora = {
        # NOTE: the proprietary in-domain corpus (not part of this release)
        # is deliberately absent. The paper reports no result from it, but its 7 tests were
        # still entering this battery and therefore the Bonferroni denominator -- so the family
        # size a reader could reconstruct from the paper did not match the one applied. Its
        # run dirs still exist on disk; do not re-add them. Dropping them makes the correction
        # slightly LESS conservative, so every verdict that moves must be reported as changed.
        "mmdocir": (f"*_{cn}_mmdocir_image_r1_all_s0_full", f"*_{cn}_mmdocir_image_r1_all_s0_{{m}}"),
        "wide19k": (f"*_{cn}_vidore_v3_image_r1_all_s0_full", f"*_{cn}_vidore_v3_image_r1_wide19k_s0_{{m}}", DEFAULT_METHODS + RESQ),
        "wide40k": (f"*_{cn}_vidore_v3_image_r1_wide40k_s0_full", f"*_{cn}_vidore_v3_image_r1_wide40k_s0_{{m}}"),
        "wide150k": (f"*_{cn}_vidore_v3_image_r1_wide150k_s0_full", f"*_{cn}_vidore_v3_image_r1_wide150k_s0_{{m}}"),
        # third model family (PaliGemma) and the within-checkpoint truncation control
        "colpali19k": (f"*_{cp}_vidore_v3_image_r1_all_s0_full",
                       f"*_{cp}_vidore_v3_image_r1_all_s0_{{m}}", NEW_METHODS + RESQ),
        "d128-19k": (f"*_{d128}_vidore_v3_image_r1_all_s0_full",
                     f"*_{d128}_vidore_v3_image_r1_all_s0_{{m}}", NEW_METHODS),
        # ladder extensions that remove the "150k is one encoder's result" limitation
        "ce-wide150k": (f"*_{ce}_vidore_v3_image_r1_wide150k_s0_full",
                        f"*_{ce}_vidore_v3_image_r1_wide150k_s0_{{m}}", WIDE_CE_METHODS),
        "cq-wide40k": (f"*_{cq}_vidore_v3_image_r1_wide40k_s0_full",
                       f"*_{cq}_vidore_v3_image_r1_wide40k_s0_{{m}}", WIDE_CQ_METHODS),
        "cq-wide150k": (f"*_{cq}_vidore_v3_image_r1_wide150k_s0_full",
                        f"*_{cq}_vidore_v3_image_r1_wide150k_s0_{{m}}", WIDE_CQ_METHODS),
        # Every cell Table 2 displays must be IN the family, or "we report the family, not a
        # selection" is not true of the table a reader actually reads. These entries close that
        # gap: the three MMDocIR cells for the encoders added in 2026-07, and ColEmbed's
        # binarization at the sizes the paper claims it certifies at. Previously those cells were
        # taken from the ledger's `noninferior` column, which is the nominal one-sided verdict and
        # carries no p, so no reader could tell which survived Bonferroni.
        "cq-mmdocir": (f"*_{cq}_mmdocir_image_r1_all_s0_full",
                       f"*_{cq}_mmdocir_image_r1_all_s0_{{m}}", NEW_METHODS),
        # cp-/d128-mmdocir read the int8 caches converted from fp16 on 2026-09-30 (#17), so
        # every cell of the family is on the int8 substrate.
        "cp-mmdocir": (f"*_{cp}-int8_mmdocir_image_r1_all_s0_full",
                       f"*_{cp}-int8_mmdocir_image_r1_all_s0_{{m}}", NEW_METHODS),
        "d128-mmdocir": (f"*_{d128}-int8_mmdocir_image_r1_all_s0_full",
                         f"*_{d128}-int8_mmdocir_image_r1_all_s0_{{m}}", NEW_METHODS),
        "ce-19k": (f"*_{ce}_vidore_v3_image_r1_all_s0_full",
                   f"*_{ce}_vidore_v3_image_r1_all_s0_{{m}}", WIDE_CE_METHODS + RESQ),
        "ce-wide40k": (f"*_{ce}_vidore_v3_image_r1_wide40k_s0_full",
                       f"*_{ce}_vidore_v3_image_r1_wide40k_s0_{{m}}", WIDE_CE_METHODS),
        "ce-mmdocir": (f"*_{ce}_mmdocir_image_r1_all_s0_full",
                       f"*_{ce}_mmdocir_image_r1_all_s0_{{m}}", WIDE_CE_METHODS),
        # second wide checkpoint: both public corpora at full size plus the 40k extended
        # point. Its EigQ runs carry no --point-label, so grid and spectral results share the
        # "all" label and one entry covers the encoder (ColPali's arrangement, not ColNomic's).
        "nr-19k": (f"*_{nr}_vidore_v3_image_r1_all_s0_full",
                   f"*_{nr}_vidore_v3_image_r1_all_s0_{{m}}", NR_METHODS + RESQ),
        "nr-mmdocir": (f"*_{nr}_mmdocir_image_r1_all_s0_full",
                       f"*_{nr}_mmdocir_image_r1_all_s0_{{m}}", NR_METHODS),
        "nr-wide40k": (f"*_{nr}_vidore_v3_image_r1_wide40k_s0_full",
                       f"*_{nr}_vidore_v3_image_r1_wide40k_s0_{{m}}", NR_WIDE_METHODS),
        "cq-19k": (f"*_{cq}_vidore_v3_image_r1_wide19k_s0_full",
                   f"*_{cq}_vidore_v3_image_r1_wide19k_s0_{{m}}", ["eq1", "eq2", "eq3", "bin"] + RESQ),
        # token-axis (pooling) curve on the two public corpora, both encoders
        "pool-cn-vidore": (f"*_{cn}_vidore_v3_image_r1_all_s0_full",
                           f"*_{cn}_vidore_v3_image_r1_all_s0_{{m}}", POOL_METHODS),
        "pool-ce-vidore": (f"*_{ce}_vidore_v3_image_r1_all_s0_full",
                           f"*_{ce}_vidore_v3_image_r1_all_s0_{{m}}", POOL_METHODS),
        "pool-cn-mmdocir": (f"*_{cn}_mmdocir_image_r1_all_s0_full",
                            f"*_{cn}_mmdocir_image_r1_all_s0_{{m}}", POOL_METHODS),
        "pool-ce-mmdocir": (f"*_{ce}_mmdocir_image_r1_all_s0_full",
                            f"*_{ce}_mmdocir_image_r1_all_s0_{{m}}", POOL_METHODS),
        # --- C19: the mid-width checkpoint and the non-LLM narrow one ---
        "c4b-19k": (f"*_{c4b}_vidore_v3_image_r1_all_s0_full",
                    f"*_{c4b}_vidore_v3_image_r1_all_s0_{{m}}", C4B_METHODS + RESQ),
        "c4b-wide40k": (f"*_{c4b}_vidore_v3_image_r1_wide40k_s0_full",
                        f"*_{c4b}_vidore_v3_image_r1_wide40k_s0_{{m}}", C4B_WIDE_METHODS),
        "c4b-mmdocir": (f"*_{c4b}_mmdocir_image_r1_all_s0_full",
                        f"*_{c4b}_mmdocir_image_r1_all_s0_{{m}}", C4B_METHODS),
        "cmvb-19k": (f"*_{cmvb}_vidore_v3_image_r1_all_s0_full",
                     f"*_{cmvb}_vidore_v3_image_r1_all_s0_{{m}}", NEW_METHODS + RESQ),
        "cmvb-mmdocir": (f"*_{cmvb}_mmdocir_image_r1_all_s0_full",
                         f"*_{cmvb}_mmdocir_image_r1_all_s0_{{m}}", NEW_METHODS),
        # --- C20: the third corpus, every encoder at point "all" ---
        "slides-ce": (f"*_{ces}_realmmrag_slides_image_r1_all_s0_full",
                      f"*_{ces}_realmmrag_slides_image_r1_all_s0_{{m}}", _slides_wide("pca512")),
        "slides-nr": (f"*_{nr}_realmmrag_slides_image_r1_all_s0_full",
                      f"*_{nr}_realmmrag_slides_image_r1_all_s0_{{m}}", _slides_wide("pca384")),
        "slides-4b": (f"*_{c4b}_realmmrag_slides_image_r1_all_s0_full",
                      f"*_{c4b}_realmmrag_slides_image_r1_all_s0_{{m}}", _slides_wide("pca320")),
        "slides-cn": (f"*_{cn}_realmmrag_slides_image_r1_all_s0_full",
                      f"*_{cn}_realmmrag_slides_image_r1_all_s0_{{m}}", SLIDES_NARROW),
        "slides-cq": (f"*_{cq}_realmmrag_slides_image_r1_all_s0_full",
                      f"*_{cq}_realmmrag_slides_image_r1_all_s0_{{m}}", SLIDES_NARROW),
        "slides-cp": (f"*_{cp}_realmmrag_slides_image_r1_all_s0_full",
                      f"*_{cp}_realmmrag_slides_image_r1_all_s0_{{m}}", SLIDES_NARROW),
        "slides-cmvb": (f"*_{cmvb}_realmmrag_slides_image_r1_all_s0_full",
                        f"*_{cmvb}_realmmrag_slides_image_r1_all_s0_{{m}}", SLIDES_NARROW),
        # --- C24: ColSmol, both descriptors pre-registered (see the RULE file for the family) ---
        "cs-19k": (f"*_{cs}_vidore_v3_image_r1_all_s0_full",
                   f"*_{cs}_vidore_v3_image_r1_all_s0_{{m}}", NEW_METHODS + RESQ),
        "slides-cs": (f"*_{cs}_realmmrag_slides_image_r1_all_s0_full",
                      f"*_{cs}_realmmrag_slides_image_r1_all_s0_{{m}}", SLIDES_CS),
        "ts8-19k": (f"*_{ts8}_vidore_v3_image_r1_all_s0_full",
                    f"*_{ts8}_vidore_v3_image_r1_all_s0_{{m}}", TS_METHODS + RESQ),
        "ts4-19k": (f"*_{ts4}_vidore_v3_image_r1_all_s0_full",
                    f"*_{ts4}_vidore_v3_image_r1_all_s0_{{m}}", TS_METHODS + RESQ),
        "slides-ts8": (f"*_{ts8}_realmmrag_slides_image_r1_all_s0_full",
                       f"*_{ts8}_realmmrag_slides_image_r1_all_s0_{{m}}", SLIDES_CS),
        "slides-ts4": (f"*_{ts4}_realmmrag_slides_image_r1_all_s0_full",
                       f"*_{ts4}_realmmrag_slides_image_r1_all_s0_{{m}}", SLIDES_CS),
        "cn3b-19k": (f"*_{cn3b}_vidore_v3_image_r1_all_s0_full",
                     f"*_{cn3b}_vidore_v3_image_r1_all_s0_{{m}}", NEW_METHODS + RESQ),
        "slides-cn3b": (f"*_{cn3b}_realmmrag_slides_image_r1_all_s0_full",
                        f"*_{cn3b}_realmmrag_slides_image_r1_all_s0_{{m}}", SLIDES_CS),
    }
    return corpora


def main():
    out = Path("runs/r1_cert")
    out.mkdir(parents=True, exist_ok=True)
    corpora = battery_corpora()
    cert = {}
    skipped = []
    export_dir = os.environ.get("BENCH_CERT_EXPORT")
    if export_dir:
        export_dir = Path(export_dir); export_dir.mkdir(parents=True, exist_ok=True)
    for cname, entry in corpora.items():
        fp, mp = entry[0], entry[1]
        methods = entry[2] if len(entry) > 2 else DEFAULT_METHODS
        try:
            _, full = per_query(fp)
        except AmbiguousRunPattern:
            raise
        except AssertionError as e:
            print(f"{cname:16s} SKIPPED: no full-precision run matching {fp} ({e})")
            skipped.append((cname, "full", str(e)))
            continue
        for m in methods:
            try:
                run_dir, meth = per_query(mp.format(m=m))
            except AmbiguousRunPattern:
                raise
            except AssertionError as e:
                # Never silent: a dropped method shrinks the family, and r1_gen_cert_table
                # divides alpha by len(cert), so every omission makes the correction WEAKER
                # for every test that survives.
                print(f"{cname:16s} {m:12s} SKIPPED: {e}")
                skipped.append((cname, m, str(e)))
                continue
            rec = noninferiority(full, meth)
            rec["run_dir"] = Path(run_dir).name
            cert[f"{cname}/{m}"] = rec
            if export_dir is not None:
                # The paper's footnote promises the battery WITH per-query scores. Run
                # directories are terabytes and stay on the host; this writes, per cell, the
                # paired per-query nDCG@10 of the uncompressed and the compressed index in the
                # order noninferiority() consumes them, so scripts/r1_recert_from_export.py can
                # rebuild every p in noninferiority.json from the artifact alone.
                import csv, gzip
                uids = sorted(set(full) & set(meth))
                with gzip.open(export_dir / f"{cname}__{m}.csv.gz", "wt", newline="") as fh:
                    w = csv.writer(fh); w.writerow(["query_uid", "ndcg10_full", "ndcg10_compressed"])
                    for u in uids:
                        w.writerow([u, f"{full[u]:.6f}", f"{meth[u]:.6f}"])
            print(f"{cname:16s} {m:42s} deficit={rec['mean_deficit']:+.4f} "
                  f"p={rec['p']:.4f} cert={rec['certified']}")
    if skipped:
        # A battery that quietly lost members is what loosens Bonferroni: r1_gen_cert_table
        # divides alpha by len(cert), so an omission makes the correction WEAKER for every
        # test that survives. Report it next to the family size or it is invisible.
        print(f"\n!! {len(skipped)} test(s) missing -- Bonferroni denominator is {len(cert)}, "
              f"not {len(cert) + len(skipped)}:")
        for cn, mn, why in skipped:
            print(f"     {cn}/{mn}: {why}")
    # Record the permutation count IN the artifact. The paper claims 10^5 and quotes a floor
    # of 10^-5; the default here is 10^4, so a rebuild that forgets BENCH_CERT_NPERM produces a
    # battery whose p-values bottom out an order of magnitude higher than the text says --
    # silently, because every verdict still looks reasonable. It happened once. Downstream
    # readers can now check rather than assume.
    n_perm = int(os.environ.get("BENCH_CERT_NPERM", 10_000))
    cert["_meta"] = {"n_perm": n_perm, "p_floor": perm_p(0, n_perm), "n_tests": len(cert),
                     "p_estimator": "(hits + 1) / (n_perm + 1)"}
    # An export run may use a small n_perm to be quick; it must not overwrite the shipped
    # battery, which the paper quotes at 1e5.
    target = (export_dir / "noninferiority_export_run.json") if export_dir else (out / "noninferiority.json")
    target.write_text(json.dumps(cert, indent=1))
    print(f"\nbattery: {len(cert)} tests at {n_perm:,} permutations (p-floor {perm_p(0, n_perm):.1e})")

    # All nine deep-ladder recipes, not just the two new operators. The other seven were
    # previously computed outside the repo, so the table they feed could not be regenerated;
    # they are here now, each carrying its run dirs so any row can be traced to the runs it
    # was fit on. A recipe that cannot be fit is recorded as an error rather than dropped
    # silently, because a table row vanishing is indistinguishable from a recipe that was
    # never run.
    print("--- deep ladder (92 queries)")
    deep = {}
    for key, disp_model, model, method, disp_method, ratio, points, shown in DEEP_RECIPES:
        try:
            r = ladder_slopes(model, method, points=points, seeds=DEEP_SEEDS)
        except (AssertionError, ValueError) as e:
            deep[key] = {"error": f"{type(e).__name__}: {e}"}
            print(f"  {key:16s} FAILED {type(e).__name__}: {e}")
            continue
        r.update({"display_model": disp_model, "display_method": disp_method,
                  "ratio": ratio, "shown_in_table": shown})
        deep[key] = r
        print(f"  {key:16s} n={r['n_queries']} slope={r['slope']:+.5f} "
              f"upper95={r['upper95']:+.5f} p={r['perm_p']:.4f}"
              f"{'' if shown else '   (omitted from the table body)'}")
    (out / "interaction_deep.json").write_text(json.dumps(deep, indent=1))

    # Kept for continuity: the two new operators under their old keys and old file name.
    (out / "interaction_new_ops.json").write_text(json.dumps(
        {m: {k: v for k, v in deep[f"cn/{m}"].items() if k in
             ("n_queries", "slope", "upper95", "perm_p", "t_p", "wilcoxon_p")}
         for m in ("eq3", "xb2") if "error" not in deep.get(f"cn/{m}", {"error": 1})}, indent=1))

    # High-power drift ceilings: same estimator, 2,419 queries instead of 92. Only
    # (model, method) triples present at EVERY point of the grid can be fit (three for WIDE_GRID,
    # four for NEST); anything missing
    # a point is skipped rather than fit on a shorter span, so no ceiling is quoted over a
    # range it was not measured on.
    # (model, methods, point grid). ColNomic's eq family lives under the wide19k label and
    # ColQwen has no "all" run at all, so each gets the grid its run dirs actually use.
    # MIXED = the as-measured wide tier (two distractor pools); NESTED = the single-pool
    # ladder from _c8_nested_ladder.sh. The nested one is what the paper should quote,
    # because it is the only one where the slope's x-axis is the sole thing that varies.
    LAYOUTS = {
        "mixed": ((cn, ["bin", "pool50", "pcapq64m32", "stack-pool50-pca64-m16"], WIDE_GRID),
                  (cn, ["eq1", "eq2", "eq3"], WIDE_SPECTRAL),
                  (ce, WIDE_CE_METHODS, WIDE_GRID),
                  (cq, ["bin"], WIDE_CQ)),
        "nested": ((cn, ["bin", "pool50", "pcapq64m32", "stack-pool50-pca64-m16"], NEST),
                   (cn, ["eq1", "eq2", "eq3"], NEST_SPECTRAL),
                   (ce, WIDE_CE_METHODS, NEST),
                   (cq, ["bin", "pool50", "pcapq64m16"], NEST_CQ)),
    }
    wide = {}
    for layout, spec in LAYOUTS.items():
        print(f"--- {layout} wide ladder")
        for model, methods, grid in spec:
            for m in methods:
                try:
                    r = wide_slopes(model, m, points=grid)
                except (AssertionError, ValueError) as e:
                    print(f"  {layout} {model}/{m}: skipped ({type(e).__name__})")
                    continue
                r["layout"] = layout
                wide[f"{layout}/{model}/{m}"] = r
                print(f"  {layout:6s} {model:28s} {m:26s} n={r['n_queries']} "
                      f"slope={r['slope']:+.5f} upper95={r['upper95']:+.5f} "
                      f"ceiling={r['ceiling_ndcg'] * 100:+.2f} pts over "
                      f"{r['doublings']:.2f} doublings")
    (out / "interaction_wide.json").write_text(json.dumps(wide, indent=1))
    print(f"-> {out}/noninferiority.json, {out}/interaction_deep.json, "
          f"{out}/interaction_new_ops.json, {out}/interaction_wide.json")


if __name__ == "__main__":
    main()

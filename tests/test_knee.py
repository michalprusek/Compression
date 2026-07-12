import numpy as np

from bench.mvcomp.knee import (
    fisher_knee,
    kneedle,
    mde_paired,
    noninferiority,
    per_query_ndcg,
    scale_interaction,
    summarize_power,
)


def test_kneedle_finds_elbow():
    x = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    y = np.array([0.849, 0.848, 0.847, 0.845, 0.840, 0.836, 0.79, 0.60])
    assert kneedle(np.log2(x), y) in (5, 6)  # knee where the cliff starts


def test_kneedle_flat_curve_returns_last():
    x = np.arange(5.0)
    y = np.full(5, 0.8)
    assert kneedle(x, y) == 4


def synthetic_qrels_and_full_run(n_queries=50, n_docs=20, seed=0):
    """50 queries x 20 candidate docs, graded qrels (a handful of relevant docs per
    query at relevance 1-3), and a `full` run whose scores correlate with relevance
    plus noise comparable in scale to the relevance gaps -- i.e. a realistic run that
    is good but not a perfect (ndcg@10==1 for every query) ranking. A perfect-scoring
    full run would make ANY perturbation look like a one-directional (and therefore
    spuriously "significant") degradation, since nothing can ever score better than
    perfect -- see the scratch exploration noted in the task-13 report. Also imported
    by test_frontier.py (same cross-test-module pattern test_offline.py already uses
    for `_make_cache` from test_cache_index.py)."""
    rng = np.random.default_rng(seed)
    qrels: dict = {}
    full_run: dict = {}
    for qi in range(n_queries):
        qid = f"q{qi}"
        doc_ids = [f"d{qi}_{j}" for j in range(n_docs)]
        rng.shuffle(doc_ids)
        rel_vals = rng.choice([3, 2, 2, 1, 1, 1, 0], size=n_docs, replace=True)
        qrels[qid] = {doc_ids[j]: int(rel_vals[j]) for j in range(n_docs) if rel_vals[j] > 0}
        noise = rng.normal(0, 1.0, n_docs)
        scores = rel_vals.astype(float) + noise
        full_run[qid] = {doc_ids[j]: float(scores[j]) for j in range(n_docs)}
    return qrels, full_run


def degraded_method_run(full_run: dict, seed: int) -> dict:
    """Method A stand-in: signal destroyed (fresh independent noise, no relevance
    correlation left) -> a large, consistent ndcg@10 drop on nearly every query."""
    rng = np.random.default_rng(seed)
    return {
        qid: {d: float(rng.normal(0, 1.0)) for d in doc_scores}
        for qid, doc_scores in full_run.items()
    }


def perturbed_method_run(full_run: dict, seed: int, noise_std: float = 0.15) -> dict:
    """Method B stand-in: full's own scores plus small independent jitter (much
    smaller than the ~1.0 relevance signal spacing) -- a stand-in for a
    lossy-but-close compression method; sometimes a touch better, sometimes a touch
    worse, no systematic degradation."""
    rng = np.random.default_rng(seed)
    return {
        qid: {d: s + float(rng.normal(0, noise_std)) for d, s in doc_scores.items()}
        for qid, doc_scores in full_run.items()
    }


def test_fisher_knee_flags_degraded_method_and_spares_tiny_perturbation():
    qrels, full_run = synthetic_qrels_and_full_run()
    method_a = degraded_method_run(full_run, seed=2)  # clearly worse
    method_b = perturbed_method_run(full_run, seed=3)  # tiny, non-systematic jitter

    flags = fisher_knee(qrels, full_run, [method_a, method_b], alpha=0.05, n_permutations=200)
    assert flags == [True, False]


# --------------------------------------------------------------------- review-driven stats


def _full_method_from_d(d) -> tuple[dict, dict]:
    """Build (full_pq, method_pq) per-query nDCG dicts whose paired difference
    full_q - method_q is exactly d[i]. full is held at 0.8; only the gap carries signal,
    so the tests control the effect size directly rather than through ranx."""
    base = 0.8
    full = {f"q{i}": base for i in range(len(d))}
    method = {f"q{i}": base - float(d[i]) for i in range(len(d))}
    return full, method


def test_per_query_ndcg_mean_matches_ranx():
    """The bridge function must agree with ranx's own mean nDCG@10 -- this is what lets
    every downstream paired test trust these per-query numbers."""
    from ranx import Qrels, Run, evaluate

    qrels, full_run = synthetic_qrels_and_full_run()
    pq = per_query_ndcg(qrels, full_run, k=10)
    assert set(pq) == set(qrels)  # keys are exactly the qrels query set
    mean_ours = float(np.mean(list(pq.values())))
    mean_ranx = float(evaluate(Qrels(qrels), Run(full_run), "ndcg@10", make_comparable=True))
    assert abs(mean_ours - mean_ranx) < 1e-9


def test_noninferiority_identical_method_is_noninferior():
    """(a) method identical to full -> zero deficit, comfortably inside the margin."""
    full, method = _full_method_from_d(np.zeros(50))
    res = noninferiority(full, method)
    assert res["noninferior"] is True
    assert res["p_value"] <= 0.05
    assert abs(res["mean_diff"]) < 1e-12


def test_noninferiority_clearly_worse_method_fails():
    """(b) method worse by 0.05 (>> 0.01 margin) with tight spread -> NOT non-inferior."""
    rng = np.random.default_rng(1)
    full, method = _full_method_from_d(0.05 + rng.normal(0, 0.001, 50))
    res = noninferiority(full, method)
    assert res["noninferior"] is False
    assert res["mean_diff"] > 0.04


def test_noninferiority_within_margin_large_n_passes():
    """(c) method worse by only 0.001 (inside the 0.01 margin), n=1000, tight -> the
    large, precise sample produces positive evidence of non-inferiority."""
    rng = np.random.default_rng(3)
    full, method = _full_method_from_d(0.001 + rng.normal(0, 0.0005, 1000))
    res = noninferiority(full, method)
    assert res["noninferior"] is True


def test_noninferiority_underpowered_does_not_certify():
    """(d) THE incentive-inversion fix: n=20, huge per-query spread, true deficit ~0.
    The old failure-to-reject knee would have called this "safe" precisely because the
    noise hid any difference; the non-inferiority test must instead FAIL to certify,
    because a weak experiment produces no positive evidence of equivalence."""
    rng = np.random.default_rng(7)
    raw = rng.normal(0, 0.4, 20)
    raw = raw - raw.mean()  # center so the true mean deficit is exactly 0.002, deterministic
    full, method = _full_method_from_d(raw + 0.002)
    res = noninferiority(full, method)
    assert res["noninferior"] is False
    # and the MDE must expose how weak the experiment was (huge vs the 0.01 margin)
    power = summarize_power(full, method)
    assert power["mde"] > 0.05


def test_scale_interaction_detects_growing_degradation():
    """(e-growing) deficit grows ~0.02 per corpus doubling -> positive slope, small p."""
    sizes = [1000, 2000, 4000, 8000]
    qids = [f"q{i}" for i in range(40)]
    rng = np.random.default_rng(0)
    points = {}
    for s in sizes:
        step = np.log2(s) - np.log2(sizes[0])
        full = {q: 0.8 for q in qids}
        method = {q: 0.8 - (0.02 * step + float(rng.normal(0, 0.005))) for q in qids}
        points[s] = (full, method)
    res = scale_interaction(points, n_permutations=2000, seed=1)
    assert res["slope_per_doubling"] > 0
    assert res["p_value"] < 0.05
    assert res["n_queries"] == 40
    assert res["sizes"] == sizes


def test_scale_interaction_flat_is_not_significant():
    """(e-flat) constant deficit, no size trend -> slope ~0, large p."""
    sizes = [1000, 2000, 4000, 8000]
    qids = [f"q{i}" for i in range(40)]
    rng = np.random.default_rng(100)  # verified: this data seed gives p ~ 0.68
    points = {}
    for s in sizes:
        full = {q: 0.8 for q in qids}
        method = {q: 0.8 - (0.03 + float(rng.normal(0, 0.02))) for q in qids}
        points[s] = (full, method)
    res = scale_interaction(points, n_permutations=2000, seed=1)
    assert res["p_value"] > 0.05
    assert abs(res["slope_per_doubling"]) < 0.01


def test_mde_paired_matches_analytic_value():
    """(f) n=92, sd=0.10 -> MDE ~ 0.029 (within 10%)."""
    mde = mde_paired(0.10, 92)
    assert abs(mde - 0.029) / 0.029 < 0.10


def test_summarize_power_reports_sd_and_mde():
    rng = np.random.default_rng(0)
    full, method = _full_method_from_d(rng.normal(0.0, 0.10, 92))
    power = summarize_power(full, method)
    assert power["n"] == 92
    assert abs(power["sd_d"] - 0.10) < 0.03  # empirical sd near the 0.10 it was drawn at
    assert abs(power["mde"] - mde_paired(power["sd_d"], 92)) < 1e-12

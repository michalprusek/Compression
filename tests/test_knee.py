import numpy as np

from bench.mvcomp.knee import fisher_knee, kneedle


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

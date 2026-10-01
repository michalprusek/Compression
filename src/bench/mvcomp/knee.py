"""Knee detection for the R1 frontier.

Two generations of criterion live here:

* the legacy `fisher_knee` / `kneedle` pair -- a knee where a compressed method first
  becomes *significantly below* full (a two-sided superiority test read the wrong way
  round), kept for continuity so both numbers can be reported side by side; and
* the review-driven non-inferiority machinery (`per_query_ndcg`, `noninferiority`,
  `scale_interaction`, `mde_paired`, `summarize_power`) that replaces "we failed to
  reject full" with a *pre-registered non-inferiority test* plus a minimum-detectable-
  effect (MDE) statement for every non-significant claim.

Why the change (peer review, three findings):

1. The old knee used failure-to-reject ("not significantly below full") as if it were
   evidence *for* equivalence. That is the absence-of-evidence fallacy, and it inverts
   the usual power incentive: a noisier, weaker experiment fails to reject more often
   and therefore looks like it found MORE safe compression. A non-inferiority
   (TOST-style, one-sided) test fixes the direction of evidence -- you can only declare
   a method safe by producing positive evidence that its deficit is smaller than a
   pre-set margin, so a underpowered experiment now *fails* to certify, as it should.
2. The scale-tolerance claim ("compression tolerance doesn't shrink with corpus size")
   was four separate underpowered per-corpus-size tests. `scale_interaction` replaces
   them with a single pooled scale x compression interaction contrast -- one slope,
   one p-value, all the data.
3. Every non-significant claim must ship with an MDE: the effect size the test had 80%
   power to catch. `mde_paired` / `summarize_power` provide it so "n.s." is never
   reported bare.
"""

import numpy as np


def kneedle(x: np.ndarray, y: np.ndarray) -> int:
    """Index of the knee of a decreasing curve y(x): max vertical distance to the
    chord between endpoints after min-max normalization. Flat curve -> last index.

    NOTE on the brief's literal formula: the task brief spells this out as
    `d = chord - y`, but that sign is inverted relative to its OWN test
    (test_kneedle_finds_elbow) -- with `chord - y`, every interior point of a
    decreasing/convex curve lies BELOW the chord, so `d` is <=0 everywhere except
    the two endpoints (tied at exactly 0), and `argmax` returns index 0, not 5/6.
    `d = y - chord` (distance ABOVE the chord -- the standard kneedle convention)
    is what actually finds the interior knee and is what's implemented here.
    """
    x = (x - x.min()) / max(x.max() - x.min(), 1e-12)
    y = (y - y.min()) / max(y.max() - y.min(), 1e-12) if y.max() > y.min() else np.zeros_like(y)
    chord = y[0] + (y[-1] - y[0]) * x
    d = y - chord
    if np.allclose(d, 0):
        return len(y) - 1
    return int(np.argmax(d))


def _holm_bonferroni(p_values: list[float], alpha: float) -> list[bool]:
    """Holm step-down: sort p-values ascending, reject while p_(i) <= alpha/(n-i);
    stop (and leave everything after unrejected) at the first failure. Returns a
    reject/not-reject flag per input index, in the ORIGINAL (unsorted) order."""
    n = len(p_values)
    order = sorted(range(n), key=lambda i: p_values[i])
    reject = [False] * n
    for rank, i in enumerate(order):
        if p_values[i] <= alpha / (n - rank):
            reject[i] = True
        else:
            break  # Holm stops rejecting at the first non-significant step
    return reject


def fisher_knee(
    qrels_dict: dict,
    full_run_dict: dict,
    method_run_dicts: list[dict],
    alpha: float = 0.05,
    n_permutations: int = 10_000,
) -> list[bool]:
    """Per-method "significantly below full" flag on ndcg@10.

    Same call path as `bench compare` / `bench.report.render.significance`: build
    ranx `Qrels`/`Run` objects straight from run DICTS (query_uid -> doc_id -> score,
    as produced by `bench.mvcomp.offline.write_run`'s run.parquet + qrels.json) and
    run `ranx.compare(..., stat_test="fisher")`. ranx's own `significant` flag is
    just a raw `p_value <= max_p` threshold with NO multiple-comparison correction
    (see ranx.statistical_tests.fisher_randomization_test) — so here `max_p=1.0` is
    passed to always get the true p-value back out of `report.comparisons`, and Holm
    correction is applied ourselves across the family of `method_run_dicts` (one
    hypothesis test per method, all against the same `full` control run).

    `n_permutations` (default 10,000, pre-registered — see design spec §2) is the
    number of random sign-flips ranx's Fisher randomization test draws per pairwise
    comparison; ranx.compare's own default (1,000) trades resolution for speed, but
    with Holm correction shrinking the effective per-test alpha as the method family
    grows, 1,000 permutations can't even in principle produce a p-value small enough
    to survive correction (min attainable p is 1/(n_permutations+1)) — so this is
    raised to a value fixed BEFORE looking at the data, not tuned post hoc.

    A method is flagged True only if it is BOTH Holm-significant AND has a lower mean
    ndcg@10 than full (the two-sided Fisher test alone can't tell direction, and a
    method that ties or beats full is never "below" it regardless of p-value).
    """
    from ranx import Qrels, Run, compare

    qrels = Qrels(qrels_dict)
    full_run = Run(full_run_dict, name="__full__")
    method_runs = [Run(d, name=f"__method_{i}__") for i, d in enumerate(method_run_dicts)]
    report = compare(
        qrels,
        [full_run, *method_runs],
        metrics=["ndcg@10"],
        stat_test="fisher",
        n_permutations=n_permutations,
        max_p=1.0,
        make_comparable=True,
    )

    full_score = report.results[full_run.name]["ndcg@10"]
    p_values, below = [], []
    for run in method_runs:
        p_values.append(report.comparisons[full_run.name, run.name]["ndcg@10"]["p_value"])
        below.append(report.results[run.name]["ndcg@10"] < full_score)

    significant = _holm_bonferroni(p_values, alpha)
    return [b and s for b, s in zip(below, significant)]


# --------------------------------------------------------------------------- review-driven
# non-inferiority machinery. Everything below operates on PER-QUERY nDCG@10 dicts
# (query_uid -> score) so the same paired queries can be differenced across methods,
# corpus sizes, etc. `per_query_ndcg` is the single bridge from ranx run/qrels dicts to
# those per-query vectors.


def per_query_ndcg(qrels_dict: dict, run_dict: dict, k: int = 10) -> dict:
    """Per-query nDCG@k as a {query_uid: score} dict, via ranx.

    ranx's `evaluate(..., return_mean=False)` populates `run.scores[metric]`, a mapping
    from query id to that query's metric value (verified against ranx 's public API:
    `dict(run.scores)` is documented in `ranx.evaluate`'s own docstring). We read that
    dict rather than the flat ndarray `return_mean=False` returns so callers get scores
    keyed by query id -- essential for the PAIRED differencing every test below does,
    which must line up the same query across two runs.

    `make_comparable=True` mirrors the rest of this module (`fisher_knee`,
    `scripts/r1_frontier.collect_runs`): queries in the run but not in qrels are dropped
    and queries in qrels but missing from the run are scored 0, so the returned dict's
    key set is exactly the qrels query set. `test_per_query_ndcg_mean_matches_ranx`
    asserts the mean of this dict equals ranx's own `evaluate(..., return_mean=True)`,
    which is the contract that lets downstream code trust these per-query numbers.
    """
    from ranx import Qrels, Run, evaluate

    metric = f"ndcg@{k}"
    from bench.eval.ties import deterministic_run
    run = Run(deterministic_run(run_dict))
    evaluate(Qrels(qrels_dict), run, metric, return_mean=False, make_comparable=True)
    return {q: float(v) for q, v in dict(run.scores[metric]).items()}


def _paired_diffs(full_pq: dict, method_pq: dict) -> np.ndarray:
    """d_q = full_q - method_q over the queries common to both dicts, in sorted-key
    order (deterministic). POSITIVE d means the method scored LOWER than full on that
    query, i.e. the method is worse -- so a positive mean(d) is a degradation."""
    common = sorted(set(full_pq) & set(method_pq))
    return np.array([full_pq[q] - method_pq[q] for q in common], dtype=float)


def noninferiority(
    full_pq: dict,
    method_pq: dict,
    margin: float = 0.01,
    n_permutations: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Paired one-sided non-inferiority permutation test on per-query nDCG@10.

    Question answered: *is the compressed method no worse than full by more than
    `margin`?* -- positive evidence for deployment safety, not "we failed to notice a
    difference". With d_q = full_q - method_q (positive = method worse):

        H0: mean(d) >= margin   (method IS inferior, by at least the margin)
        H1: mean(d) <  margin   (method is NON-inferior -- deficit smaller than margin,
                                 possibly negative i.e. the method is actually better)

    We reject H0 -> declare non-inferior. This is the one-sided half of a TOST: for a
    parity/deployment decision only the "not meaningfully worse" side matters, so we do
    not also test the upper margin.

    Permutation scheme (paired one-sided shift test via sign-flipping). Shift each
    paired difference by the margin, e_q = d_q - margin; the null boundary is mean(e)=0.
    Under that boundary the sign of each e_q is exchangeable (the paired-differences
    symmetry assumption: at the boundary +e_q and -e_q are equally likely), so the
    reference distribution is generated by drawing an independent random +/-1 for each
    query and recomputing the mean of sign_q * e_q. The observed statistic is
    obs = mean(e) = mean(d) - margin, and

        p = P( mean(sign .* (d - margin)) <= mean(d - margin) )

    counts how often a random sign-flip lands as low as (as far into the non-inferior
    tail as) what we observed. A small p means the observed mean-deficit is unusually
    negative under the null -> the method is non-inferior. We use the Monte-Carlo
    unbiased estimator p = (#{perm <= obs} + 1) / (n_permutations + 1) (the +1/+1
    includes the identity relabelling, so p is never exactly 0 and the test stays valid
    at finite `n_permutations`). Reject H0 (noninferior=True) when p <= alpha.

    Why this is the incentive fix: a noisy, underpowered experiment makes obs sit near 0
    relative to the wide sign-flip distribution, so p stays large and non-inferiority is
    NOT declared -- the opposite of the old failure-to-reject knee, where more noise
    bought more spurious "safe compression". See `test_noninferiority_underpowered`.

    Margin default = 0.01 nDCG@10. The parity gate elsewhere in this project treats runs
    as indistinguishable within a noise floor of ~0.003 nDCG@10 (seed-to-seed / numeric
    jitter); 0.01 is ~3x that floor -- comfortably above what we can't measure, yet a
    small enough retrieval-quality give-up to be operationally irrelevant for the
    storage/latency wins compression buys. It is pre-registered here (fixed before
    looking at the ladder data), not tuned to a result.

    Returns {"mean_diff": mean(d), "margin", "p_value", "noninferior": bool, "n": #pairs}.
    """
    d = _paired_diffs(full_pq, method_pq)
    n = len(d)
    if n == 0:
        return {"mean_diff": float("nan"), "margin": margin, "p_value": 1.0,
                "noninferior": False, "n": 0}
    e = d - margin
    obs = float(e.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
    perm_means = (signs * e).mean(axis=1)
    # <= obs, with a small tolerance so the identity (all +1) case, which reproduces obs
    # exactly, is counted as "at least as extreme" rather than lost to float rounding.
    p = float((perm_means <= obs + 1e-12).sum() + 1) / (n_permutations + 1)
    return {
        "mean_diff": float(d.mean()),
        "margin": margin,
        "p_value": p,
        "noninferior": bool(p <= alpha),
        "n": n,
    }


def _pooled_slope(centered_logs: np.ndarray, D: np.ndarray) -> float:
    """OLS slope of D (n_queries x n_sizes) regressed on log-size, pooled over all
    (query, size) cells. `centered_logs` is log2(size) - mean, one per size column.

    Pooling n_queries copies of the same size grid: with X = tile(centered_logs) the
    intercept term drops (sum(centered_logs)=0), so slope = sum_{q,s} c_s * D[q,s]
    divided by n_queries * sum(c_s^2). The overall mean of D cancels for the same
    reason, which is exactly why permuting D WITHIN a query (below) leaves the
    denominator fixed and only reshuffles the numerator."""
    num = float((D * centered_logs).sum())
    denom = float(D.shape[0] * (centered_logs @ centered_logs))
    return num / denom


def scale_interaction(points: dict, n_permutations: int = 10_000, seed: int = 0) -> dict:
    """Single scale x compression INTERACTION contrast, replacing N underpowered
    per-corpus-size tests.

    `points` maps corpus size -> (full_pq, method_pq), the per-query nDCG@10 dicts for
    that size, and MUST share query ids across sizes (the test is paired within query
    across sizes). Per query q and size s we form d_{q,s} = full - method (positive =
    method worse), giving a queries x sizes matrix D.

    Statistic: the OLS slope of d on log2(corpus size), pooled over all (q, s) cells --
    "how many nDCG@10 points of extra degradation per doubling of the corpus". A slope
    of ~0 is the scale-tolerance claim: compression costs the same regardless of corpus
    size. A positive slope means compression hurts more as the corpus grows.

    Null (no scale dependence): given a query, its set of d-values is exchangeable across
    sizes -- so we permute the size labels WITHIN each query independently (shuffle each
    row of D) and recompute the pooled slope. This preserves each query's own level and
    spread of degradation while destroying any systematic size trend. Two-sided p =
    (#{|perm slope| >= |obs slope|} + 1) / (n_permutations + 1).

    Returns {"slope_per_doubling", "p_value", "n_queries", "sizes"} (sizes sorted
    ascending). Requires >= 2 distinct sizes and >= 1 common query.
    """
    sizes = sorted(points.keys())
    if len(sizes) < 2:
        raise ValueError(f"scale_interaction needs >= 2 corpus sizes, got {sizes}")

    common: set | None = None
    for s in sizes:
        full_pq, method_pq = points[s]
        keys = set(full_pq) & set(method_pq)
        common = keys if common is None else (common & keys)
    common = sorted(common or [])
    n_q = len(common)
    if n_q == 0:
        raise ValueError("scale_interaction: no query id is common to every corpus size")

    D = np.empty((n_q, len(sizes)), dtype=float)
    for si, s in enumerate(sizes):
        full_pq, method_pq = points[s]
        for qi, q in enumerate(common):
            D[qi, si] = full_pq[q] - method_pq[q]

    logs = np.log2(np.array(sizes, dtype=float))
    centered = logs - logs.mean()
    obs = _pooled_slope(centered, D)

    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_permutations):
        Dp = rng.permuted(D, axis=1)  # independent shuffle of size labels per query row
        if abs(_pooled_slope(centered, Dp)) >= abs(obs) - 1e-12:
            count += 1
    p = (count + 1) / (n_permutations + 1)
    return {
        "slope_per_doubling": obs,
        "p_value": float(p),
        "n_queries": n_q,
        "sizes": sizes,
    }


def mde_paired(sd_d: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable effect for a two-sided paired test: the smallest true mean
    paired difference this test could catch `power` (default 80%) of the time at level
    `alpha` (default two-sided 0.05).

    Normal-approximation formula MDE = (z_{1-alpha/2} + z_{power}) * sd_d / sqrt(n),
    where sd_d is the standard deviation of the paired differences d_q and n the number
    of pairs. This is the number that must accompany every "n.s." claim: a non-
    significant result with an MDE of, say, 0.03 nDCG@10 means "we could have detected a
    degradation of 0.03 or larger but did not", which is informative; the same n.s. with
    an MDE of 0.15 means the experiment was simply too weak to conclude anything.
    """
    from scipy.stats import norm

    if n <= 0 or sd_d < 0:
        return float("nan")
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return float(z * sd_d / np.sqrt(n))


def summarize_power(
    full_pq: dict, method_pq: dict, alpha: float = 0.05, power: float = 0.8
) -> dict:
    """Power summary for the paired full-vs-method comparison: the SD of the per-query
    differences d_q = full - method and the resulting MDE (see `mde_paired`). Returns
    {"sd_d", "n", "mde"}; with < 2 common queries sd_d/mde are NaN (no spread to
    estimate)."""
    d = _paired_diffs(full_pq, method_pq)
    n = len(d)
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    mde = mde_paired(sd, n, alpha, power) if n > 1 else float("nan")
    return {"sd_d": sd, "n": n, "mde": mde}

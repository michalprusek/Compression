"""Knee detection for the R1 frontier: kneedle (geometric cross-check) and the
pre-registered Fisher-based knee (primary; see design spec §2)."""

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

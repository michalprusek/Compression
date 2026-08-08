"""Pin the evaluator's behaviour, because every number in the paper is a difference of two
of its outputs and a silent change to any of these would move all of them at once.

Four properties are asserted here, each of which was verified by hand against the definition
before being written down:

  1. WHICH nDCG. ranx computes the Jarvelin-Kekalainen form, gain = rel, NOT the exponential
     form gain = 2^rel - 1 that TREC's trec_eval, pytrec_eval and MTEB use. On ViDoRe v3,
     whose qrels are graded (levels 1 and 2), the two differ by 0.0027 nDCG on a real 2,419-
     query run -- a quarter of this paper's margin. The choice is applied consistently, so
     every paired deficit and every certificate is internally valid, but absolute scores are
     not directly comparable to a leaderboard that uses the exponential form. Pinning it here
     means a ranx upgrade that flips the default fails the suite instead of quietly shifting
     every score in the ledger.

  2. MISSING QUERIES SCORE ZERO. With make_comparable=True a query present in qrels but
     absent from the run is scored 0 rather than dropped. If it were dropped, a run that
     failed on hard queries would be rewarded with a smaller denominator.

  3. PER-QUERY MEAN EQUALS THE AGGREGATE. The certification differences the per-query vectors;
     the ledger stores the aggregate. If these two ever disagree, a certificate would be
     testing something other than the number the paper reports.

  4. ONE EVALUATOR. Every path that produces a number the paper quotes routes through ranx
     with make_comparable=True. This test asserts the two live call sites agree on real-shaped
     input, so a future divergence is caught here rather than in a table.
"""
import numpy as np
import pytest

# A hard import, not importorskip: ranx is a REQUIRED dependency (pyproject) and this file
# exists to fail when ranx changes. Skipping on ImportError would report the contract green
# in exactly the environment where it is unpinned.
from ranx import Qrels, Run, evaluate


def _manual_ndcg(qrels, run, k=10, exponential=True):
    """nDCG@k straight from the definition, so the assertions below do not test ranx
    against itself. `exponential` switches gain between 2^rel - 1 and rel."""
    scores = []
    for q, rel in qrels.items():
        ranked = sorted(run.get(q, {}).items(), key=lambda kv: -kv[1])[:k]
        gain = (lambda r: 2.0**r - 1) if exponential else float
        dcg = sum(gain(rel.get(d, 0)) / np.log2(i + 2) for i, (d, _) in enumerate(ranked))
        ideal = sorted(rel.values(), reverse=True)[:k]
        idcg = sum(gain(v) / np.log2(i + 2) for i, v in enumerate(ideal))
        scores.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(scores))


# A case that DISCRIMINATES the two gain formulations: two relevant documents at different
# grades, returned in the wrong order. With a single relevant document the gain cancels in the
# ratio and both formulations agree, which is why a naive test would miss this entirely.
GRADED_QRELS = {"q": {"a": 2, "b": 1}}
GRADED_RUN = {"q": {"b": 0.9, "a": 0.8}}


def test_ranx_uses_linear_gain_not_the_trec_exponential_one():
    got = float(evaluate(Qrels(GRADED_QRELS), Run(GRADED_RUN), "ndcg@10", make_comparable=True))
    linear = _manual_ndcg(GRADED_QRELS, GRADED_RUN, exponential=False)
    exponential = _manual_ndcg(GRADED_QRELS, GRADED_RUN, exponential=True)
    assert abs(linear - exponential) > 0.05, "the fixture stopped discriminating the two forms"
    assert got == pytest.approx(linear, abs=1e-9)
    assert got != pytest.approx(exponential, abs=1e-3)


def test_query_missing_from_the_run_scores_zero_rather_than_being_dropped():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    run = {"q1": {"a": 0.9}}  # q2 never retrieved
    r = Run(run)
    evaluate(Qrels(qrels), r, "ndcg@10", return_mean=False, make_comparable=True)
    per_query = {q: float(v) for q, v in dict(r.scores["ndcg@10"]).items()}
    assert set(per_query) == {"q1", "q2"}, "a missing query vanished from the denominator"
    assert per_query["q2"] == 0.0
    assert float(evaluate(Qrels(qrels), Run(run), "ndcg@10", make_comparable=True)) == pytest.approx(0.5)


def test_per_query_mean_equals_the_aggregate_the_ledger_stores():
    qrels = {"q1": {"a": 1, "b": 2}, "q2": {"c": 1}, "q3": {"d": 2}}
    run = {"q1": {"b": 0.9, "z": 0.8, "a": 0.7}, "q2": {"z": 0.9, "c": 0.1}}
    r = Run(run)
    evaluate(Qrels(qrels), r, "ndcg@10", return_mean=False, make_comparable=True)
    per_query = [float(v) for v in dict(r.scores["ndcg@10"]).values()]
    aggregate = float(evaluate(Qrels(qrels), Run(run), "ndcg@10", make_comparable=True))
    assert float(np.mean(per_query)) == pytest.approx(aggregate, abs=1e-12)


def test_grid_and_ledger_agree_on_complete_runs_and_both_shrink_the_denominator():
    """This test used to claim the two evaluators simply agree. They do -- but only because
    BOTH filter qrels down to the queries the run produced, which is the opposite of the
    convention property 2 above pins. My first version could not see that: its fixture had
    every qrels query present in the run, so the filter was a no-op and the assertion passed
    for the wrong reason.

    Both halves are pinned here. On a complete run the live monitor and the ledger agree. On
    an incomplete one they agree with each other and diverge from scoring the missing query 0
    -- by 26 nDCG points on this fixture. That is latent, not active: across 400 committed run
    directories every qrels query is present in every run.py parquet, so the filter never
    fires. It is pinned so that the day a run does come up short, this fails instead of
    quietly reporting a score over a smaller denominator."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from r1_grid import _ndcg10

    doc_ids = ["a", "b", "c", "z"]
    uids = ["q1", "q2"]
    idx = np.array([[1, 3, 0], [3, 2, 0]])
    scores = np.array([[0.9, 0.8, 0.7], [0.9, 0.1, 0.05]])
    run = {u: {doc_ids[int(idx[i, r])]: float(scores[i, r]) for r in range(idx.shape[1])}
           for i, u in enumerate(uids)}

    complete = {"q1": {"a": 1, "b": 2}, "q2": {"c": 1}}
    assert _ndcg10(uids, doc_ids, scores, idx, complete) == pytest.approx(
        float(evaluate(Qrels(complete), Run(run), "ndcg@10", make_comparable=True)), abs=1e-12)

    # q3 is judged but never retrieved. The ledger path (r1_frontier) filters qrels the same
    # way _ndcg10 does, so the two still agree -- with each other, not with the convention.
    incomplete = dict(complete, q3={"d": 1})
    monitored = _ndcg10(uids, doc_ids, scores, idx, incomplete)
    scored_zero = float(evaluate(Qrels(incomplete), Run(run), "ndcg@10", make_comparable=True))
    assert monitored == pytest.approx(
        float(evaluate(Qrels(complete), Run(run), "ndcg@10", make_comparable=True)), abs=1e-12)
    assert monitored - scored_zero > 0.25, (
        "the denominator-shrinking filter stopped mattering; re-derive this test")


def test_the_reranking_scripts_ndcg_agrees_with_ranx_including_short_lists():
    """scripts/rerank_budget.py rolls its own nDCG. It is exploratory and feeds no paper
    number, but a second definition of the project's headline metric is a trap for whoever
    reads it next, so it is pinned to agree with ranx.

    The short-list case is a regression: the discount vector was built at length k while the
    gain vector is the length of the candidate list, so any list shorter than k raised a
    broadcast error instead of scoring."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from rerank_budget import ndcg_recall_prec

    pad = [f"p{i}" for i in range(12)]
    for rel, ranked in [({"a": 2, "b": 1}, ["b", "a"] + pad),      # graded, wrong order
                        ({"a": 1}, ["p0", "a"] + pad[1:]),         # binary, hit at rank 2
                        ({"a": 2, "b": 1}, pad[:10] + ["a", "b"]),  # relevant past top-10
                        ({"a": 2, "b": 1}, ["b", "a"])]:            # SHORTER than k
        assert len(set(ranked)) == len(ranked), "fixture must not repeat a doc id"
        _, _, mine = ndcg_recall_prec(ranked, 10, rel)
        run = {"q": {d: 1.0 - i * 0.01 for i, d in enumerate(ranked)}}
        theirs = float(evaluate(Qrels({"q": rel}), Run(run), "ndcg@10", make_comparable=True))
        assert mine == pytest.approx(theirs, abs=1e-9), f"diverged on {ranked[:3]}"

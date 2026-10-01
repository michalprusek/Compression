"""Deterministic tie-breaking (bench.eval.ties): the order among tied documents must not depend
on insertion order, and must be doc_id ascending (audit 2026-09-30, finding F1)."""

import random

import pytest

from bench.eval.ties import deterministic_run


def _order(run, q):
    return [d for d, _ in sorted(run[q].items(), key=lambda kv: -kv[1])]


def test_ties_broken_by_doc_id_ascending():
    run = {"q": {"b": 0.5, "a": 0.5, "c": 0.9, "d": 0.1}}
    assert _order(deterministic_run(run), "q") == ["c", "a", "b", "d"]


def test_insertion_order_does_not_matter():
    docs = {f"d{i:03d}": round(random.Random(i).random(), 1) for i in range(60)}  # many ties
    keys = list(docs)
    orders = set()
    for seed in range(5):
        random.Random(seed).shuffle(keys)
        orders.add(tuple(_order(deterministic_run({"q": {k: docs[k] for k in keys}}), "q")))
    assert len(orders) == 1


def test_scores_strictly_decreasing_no_ties_left():
    run = deterministic_run({"q": {"x": 1.0, "y": 1.0, "z": 1.0}})
    assert len(set(run["q"].values())) == 3


def test_ndcg_invariant_to_insertion_order_with_ties():
    ranx = pytest.importorskip("ranx")
    qrels = {"q": {"b": 1}}
    # "a" and "b" tie at the top; with doc_id order "a" comes first, so b sits at rank 2.
    vals = set()
    for docs in ({"a": 1.0, "b": 1.0, "c": 0.5}, {"b": 1.0, "a": 1.0, "c": 0.5}):
        v = ranx.evaluate(ranx.Qrels(qrels), ranx.Run(deterministic_run({"q": docs})), "ndcg@10")
        vals.add(round(float(v), 9))
    assert vals == {round(1 / 1.5849625007211562, 9)}

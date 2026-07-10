import numpy as np
import pandas as pd

from scripts.r1_build_ladder import build_ladder


def _toy(n_pages=100, n_q=30, seed=0):
    rng = np.random.default_rng(seed)
    corpus = pd.DataFrame({
        "doc_id": [f"p{i}" for i in range(n_pages)],
        "subset": ["a" if i < 50 else "b" for i in range(n_pages)],
    })
    qrels = pd.DataFrame({
        "query_uid": [f"q{i}" for i in range(n_q)],
        "doc_id": [f"p{rng.integers(0, n_pages)}" for _ in range(n_q)],
        "relevance": 1,
    })
    return corpus, qrels


def test_golds_in_every_point_and_nested():
    corpus, qrels = _toy()
    lad = build_ladder(corpus, qrels, qrels["query_uid"].tolist(),
                       sizes=[20, 50, 100], seeds=[0, 1], gold_budget=15, rng_seed=0)
    golds = set(lad["gold_pages"])
    assert len(golds) <= 15
    for size, seeds in lad["points"].items():
        for s, pages in seeds.items():
            assert golds <= set(pages)
            assert len(pages) == int(size)
    assert set(lad["points"]["20"]["s0"]) <= set(lad["points"]["50"]["s0"])


def test_deterministic():
    corpus, qrels = _toy()
    kw = dict(sizes=[20, 50], seeds=[0], gold_budget=15, rng_seed=0)
    a = build_ladder(corpus, qrels, qrels["query_uid"].tolist(), **kw)
    b = build_ladder(corpus, qrels, qrels["query_uid"].tolist(), **kw)
    assert a == b

import numpy as np

from scripts.r1_dense_ladder import dense_point_run


def test_restriction_ranking_and_run_dict_shape():
    ids = ["d0", "d1", "d2", "d3", "d4", "d5"]
    rng = np.random.default_rng(0)
    dmat = rng.standard_normal((6, 8)).astype(np.float32)
    q_uids = ["qa", "qb"]
    qmat = rng.standard_normal((2, 8)).astype(np.float32)
    point_docids = ["d1", "d3", "d4", "d5"]  # restrict; d0, d2 excluded
    qrels = {"qa": {"d3": 1}, "qb": {"d5": 1}}

    uids, sub_ids, scores, idx = dense_point_run(qmat, q_uids, ids, dmat, point_docids, qrels, top_k=10)

    # restriction: only point docs survive, kept in ids order (not point_docids order)
    assert sub_ids == ["d1", "d3", "d4", "d5"]
    assert "d0" not in sub_ids and "d2" not in sub_ids
    # both queries kept (each has its gold in the subset); k clamps to the 4 subset docs
    assert uids == ["qa", "qb"]
    assert scores.shape == (2, 4) and idx.shape == (2, 4)

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    for qi, u in enumerate(uids):
        q = qmat[q_uids.index(u)]
        sims = [cos(q, dmat[ids.index(d)]) for d in sub_ids]
        # top-1 is the true cosine argmax within the restricted subset
        assert sub_ids[idx[qi, 0]] == sub_ids[int(np.argmax(sims))]
        # scores are sorted descending
        assert all(scores[qi, r] >= scores[qi, r + 1] - 1e-6 for r in range(scores.shape[1] - 1))

    # run-dict shape: one entry per kept query, each ranking all 4 subset docs
    run = {
        u: {sub_ids[int(idx[qi, r])]: float(scores[qi, r]) for r in range(idx.shape[1])}
        for qi, u in enumerate(uids)
    }
    assert set(run) == {"qa", "qb"}
    assert all(len(v) == 4 for v in run.values())


def test_drops_queries_without_gold_in_subset():
    ids = ["d0", "d1", "d2", "d3"]
    dmat = np.eye(4, dtype=np.float32)  # orthonormal -> unambiguous cosine
    q_uids = ["qa", "qb"]
    qmat = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
    point_docids = ["d0", "d1"]  # d2, d3 excluded
    qrels = {"qa": {"d0": 1}, "qb": {"d2": 1}}  # qb's only gold (d2) is outside the subset

    uids, sub_ids, scores, idx = dense_point_run(qmat, q_uids, ids, dmat, point_docids, qrels)

    assert uids == ["qa"]  # qb dropped: no gold in the restricted subset
    assert sub_ids == ["d0", "d1"]
    assert scores.shape == (1, 2)
    assert sub_ids[idx[0, 0]] == "d0"  # qa retrieves its gold first


def test_topk_clamps_to_subset_size():
    ids = ["a", "b", "c"]
    dmat = np.eye(3, dtype=np.float32)
    q_uids = ["q"]
    qmat = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    qrels = {"q": {"a": 1}}

    uids, sub_ids, scores, idx = dense_point_run(qmat, q_uids, ids, dmat, ["a", "b"], qrels, top_k=100)

    assert uids == ["q"]
    assert scores.shape == (1, 2) and idx.shape == (1, 2)  # clamped to 2 subset docs, not 100

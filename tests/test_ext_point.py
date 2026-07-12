import pandas as pd

from scripts.r1_ext_point import build_ext_indices


def _vidore(n=10):
    # two subset blocks, so corpus position != trivial identity for later docs
    return pd.DataFrame({
        "doc_id": [f"v{i}" for i in range(n)],
        "subset": ["a"] * (n // 2) + ["b"] * (n - n // 2),
    })


def test_positions_prefix_and_sizes():
    vidore = _vidore(10)
    dist = pd.DataFrame({"doc_id": [f"d{i}" for i in range(4)]})
    ladder = ["v2", "v5", "v9"]  # a ladder point (corpus positions 2, 5, 9)
    n_vidore_cache = 10

    page_indices, doc_ids = build_ext_indices(vidore, ladder, n_vidore_cache, dist)

    # vidore block: page_indices are the ladder docs' corpus positions, doc_ids echo them
    assert page_indices[:3] == [2, 5, 9]
    assert doc_ids[:3] == ["v2", "v5", "v9"]
    # distractor block: contiguous cache rows starting at the vidore offset, prefixed ids
    assert page_indices[3:] == [10, 11, 12, 13]
    assert doc_ids[3:] == ["dist/d0", "dist/d1", "dist/d2", "dist/d3"]
    # sizes add up and stay position-aligned
    assert len(page_indices) == len(doc_ids) == len(ladder) + len(dist)


def test_dist_ids_never_collide_with_qrels():
    vidore = _vidore(3)
    # distractor corpus deliberately reuses vidore ids to prove the prefix, not luck,
    # is what keeps them out of qrels
    dist = pd.DataFrame({"doc_id": ["v0", "v1", "x"]})
    ladder = ["v0", "v1", "v2"]

    page_indices, doc_ids = build_ext_indices(vidore, ladder, 3, dist)

    qrels_ids = {"v0", "v1", "v2"}  # qrels reference real vidore doc_ids
    dist_ids = set(doc_ids[3:])
    assert dist_ids.isdisjoint(qrels_ids)
    assert all(d.startswith("dist/") for d in doc_ids[3:])
    # every doc_id is unique across the combined point (no accidental collisions)
    assert len(set(doc_ids)) == len(doc_ids)
    # distractor rows sit strictly above every vidore cache page
    assert min(page_indices[3:]) >= 3


def test_offset_respected_when_cache_larger_than_ladder():
    # cache holds the FULL vidore corpus (offset 6) even though the ladder point picks 2
    vidore = _vidore(6)
    dist = pd.DataFrame({"doc_id": ["d0", "d1"]})
    ladder = ["v1", "v4"]

    page_indices, doc_ids = build_ext_indices(vidore, ladder, len(vidore), dist)

    assert page_indices == [1, 4, 6, 7]
    assert doc_ids == ["v1", "v4", "dist/d0", "dist/d1"]

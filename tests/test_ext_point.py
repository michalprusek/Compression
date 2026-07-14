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


def test_dist_count_zero_means_all():
    # default (0) keeps today's behavior: every distractor row is selected
    vidore = _vidore(4)
    dist = pd.DataFrame({"doc_id": [f"d{i}" for i in range(6)]})
    ladder = ["v0", "v3"]

    page_indices, doc_ids = build_ext_indices(vidore, ladder, len(vidore), dist, dist_count=0)

    assert page_indices == [0, 3, 4, 5, 6, 7, 8, 9]
    assert doc_ids == ["v0", "v3", "dist/d0", "dist/d1", "dist/d2", "dist/d3", "dist/d4", "dist/d5"]


def test_dist_count_selects_first_n_rows_in_manifest_order():
    # --dist-count N: only the FIRST N rows of dist_corpus_df, in manifest order, become
    # distractors -- but they still land at cache rows n_vidore_cache_pages.., exactly as
    # if the cache only held those N pages (the full cache is untouched, only the selection
    # shrinks).
    vidore = _vidore(4)
    dist = pd.DataFrame({"doc_id": [f"d{i}" for i in range(6)]})
    ladder = ["v0", "v3"]
    n_vidore_cache = len(vidore)

    page_indices, doc_ids = build_ext_indices(vidore, ladder, n_vidore_cache, dist, dist_count=3)

    # sizes: ladder pages + N distractors (not the full 6)
    assert len(page_indices) == len(doc_ids) == len(ladder) + 3
    # vidore block unaffected
    assert page_indices[:2] == [0, 3]
    assert doc_ids[:2] == ["v0", "v3"]
    # distractor block: only the first 3 rows (d0, d1, d2), contiguous from the cache offset
    assert page_indices[2:] == [4, 5, 6]
    assert doc_ids[2:] == ["dist/d0", "dist/d1", "dist/d2"]


def test_dist_count_doc_ids_subset_of_full_selection():
    # nesting property: the doc_ids picked with a smaller --dist-count are a strict prefix
    # (hence a subset) of the doc_ids picked with a larger one / with dist_count=0 (all)
    vidore = _vidore(4)
    dist = pd.DataFrame({"doc_id": [f"d{i}" for i in range(8)]})
    ladder = ["v1"]
    n_vidore_cache = len(vidore)

    _, doc_ids_all = build_ext_indices(vidore, ladder, n_vidore_cache, dist, dist_count=0)
    _, doc_ids_partial = build_ext_indices(vidore, ladder, n_vidore_cache, dist, dist_count=5)

    dist_ids_all = doc_ids_all[len(ladder):]
    dist_ids_partial = doc_ids_partial[len(ladder):]
    assert len(dist_ids_partial) == 5
    assert dist_ids_partial == dist_ids_all[:5]  # strict prefix, not just a subset
    assert set(dist_ids_partial).issubset(set(doc_ids_all))


def test_dist_count_larger_than_corpus_clamps_to_all():
    # pandas .head(n) with n beyond the frame length just returns everything -- N larger
    # than the distractor corpus should behave the same as dist_count=0 (all pages).
    vidore = _vidore(2)
    dist = pd.DataFrame({"doc_id": ["d0", "d1", "d2"]})
    ladder = ["v0"]

    page_indices, doc_ids = build_ext_indices(vidore, ladder, len(vidore), dist, dist_count=1000)

    assert len(doc_ids) == len(ladder) + 3
    assert doc_ids[1:] == ["dist/d0", "dist/d1", "dist/d2"]

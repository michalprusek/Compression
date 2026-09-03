"""The slides loader's parsing and its two loud guards.

The guards exist because each failure would score as a plausible number rather than raise:
a query whose gold page is absent scores 0 forever and reads as a hard query; a duplicate
doc_id makes two pages one and shifts every positional page index after it.
"""
import io
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bench.datasets import realmmrag_slides as rs


@pytest.mark.parametrize("name,deck,page,ext", [
    ("ibm-1q17-earnings-charts_page_15.png", "ibm-1q17-earnings-charts", 15, "png"),
    ("How to Future Proof Your ECM Solution_page_32.png", "How to Future Proof Your ECM Solution", 32, "png"),
    ("a_page_b_page_7.PNG", "a_page_b", 7, "png"),   # only the LAST _page_ is the separator
])
def test_split_filename(name, deck, page, ext):
    assert rs._split_filename(name) == (deck, page, ext)


def test_split_filename_rejects_unparseable():
    with pytest.raises(ValueError):
        rs._split_filename("no_page_marker.png")


def test_safe_makes_shell_safe_and_stable():
    s = rs._safe("How to Future Proof Your ECM Solution")
    assert " " not in s and "/" not in s
    assert rs._safe(s) == s  # idempotent, so doc_id == on-disk stem survives a second pass


def _write_parquet(path: Path, rows: list[dict]) -> None:
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    table = pa.table({
        "id": pa.array([r["id"] for r in rows], pa.int64()),
        "image": pa.array([{"bytes": png, "path": r["fn"]} for r in rows],
                          pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "image_filename": pa.array([r["fn"] for r in rows]),
        "query": pa.array([r.get("q") for r in rows], pa.string()),
        "rephrase_level_1": pa.array([None] * len(rows), pa.string()),
        "rephrase_level_2": pa.array([None] * len(rows), pa.string()),
        "rephrase_level_3": pa.array([None] * len(rows), pa.string()),
        "answer": pa.array([None] * len(rows), pa.string()),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _run_prepare(tmp_path, monkeypatch, rows_by_subset):
    """Point snapshot_download at local parquets and dataset_dir at tmp, then prepare()."""
    repos = {}
    for subset, hf_id in rs.SUBSETS.items():
        repo = tmp_path / "hub" / subset
        _write_parquet(repo / "data" / "test-00000-of-00001.parquet", rows_by_subset.get(subset, []))
        repos[hf_id] = str(repo)
    monkeypatch.setattr(rs, "snapshot_download", lambda hf_id, **kw: repos[hf_id])
    monkeypatch.setattr(rs, "dataset_dir", lambda name: tmp_path / "datasets" / name)
    import bench.schema as schema
    monkeypatch.setattr(schema, "dataset_dir", lambda name: tmp_path / "datasets" / name)
    rs.prepare()
    d = tmp_path / "datasets" / rs.DATASET_NAME
    return (pd.read_parquet(d / "corpus.parquet"), pd.read_parquet(d / "queries.parquet"),
            pd.read_parquet(d / "qrels.parquet"), d)


def test_prepare_dedupes_pages_and_keeps_only_real_queries(tmp_path, monkeypatch):
    rows = {"finslides": [
        {"id": 0, "fn": "deck-a_page_1.png", "q": "what is x"},
        {"id": 1, "fn": "deck-a_page_1.png", "q": "what is y"},     # second query, same page
        {"id": 2, "fn": "deck-a_page_2.png", "q": None},            # corpus-only page
        {"id": 3, "fn": "deck-a_page_3.png", "q": "   "},           # whitespace = no query
    ], "techslides": [
        {"id": 0, "fn": "My Deck_page_9.png", "q": "how many"},     # same id as finslides/0: must not collide
    ]}
    corpus, queries, qrels, d = _run_prepare(tmp_path, monkeypatch, rows)
    assert len(corpus) == 4, corpus["doc_id"].tolist()
    assert len(queries) == 3
    assert len(qrels) == 3
    assert set(queries["language"]) == {"english"}
    assert queries["query_uid"].is_unique
    assert corpus["doc_id"].is_unique
    # doc_id, source_doc and on-disk path agree and are shell-safe
    row = corpus[corpus["doc_id"] == "techslides/My_Deck/p9"].iloc[0]
    assert row["source_doc"] == "techslides/My_Deck"
    assert " " not in row["image_path"] and (d / row["image_path"]).exists()
    # both queries on deck-a page 1 point at the same gold
    golds = qrels[qrels["query_uid"].str.startswith("finslides/")]["doc_id"].tolist()
    assert golds.count("finslides/deck-a/p1") == 2
    assert (d / "queries_aux.parquet").exists()


def test_prepare_refuses_duplicate_row_ids_within_a_subset(tmp_path, monkeypatch):
    rows = {"finslides": [
        {"id": 5, "fn": "d_page_1.png", "q": "a"},
        {"id": 5, "fn": "d_page_2.png", "q": "b"},
    ]}
    with pytest.raises(ValueError, match="duplicate row id"):
        _run_prepare(tmp_path, monkeypatch, rows)


def test_prepare_refuses_a_query_whose_gold_is_missing(tmp_path, monkeypatch):
    """Mutation: make the corpus arrive empty while the qrel still names p1, and confirm the
    guard fires. A silent miss here scores that query 0 forever and looks like difficulty."""
    rows = {"finslides": [{"id": 0, "fn": "d_page_1.png", "q": "a"}]}
    orig = pd.DataFrame  # captured BEFORE patching, so the fake can delegate without recursing

    def empty_corpus_only(data=None, *a, **k):
        if isinstance(data, list) and data and isinstance(data[0], dict) and "image_path" in data[0]:
            return orig(columns=list(data[0].keys()))
        return orig(data, *a, **k)

    monkeypatch.setattr(rs.pd, "DataFrame", empty_corpus_only)
    with pytest.raises(RuntimeError, match="missing from corpus"):
        _run_prepare(tmp_path, monkeypatch, rows)

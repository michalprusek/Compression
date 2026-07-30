import shutil

import pytest

from scripts.r1_distractors import (
    build_manifest,
    mark_zip_processed,
    read_processed_zips,
    remaining_zips,
    render_pdf,
    write_dataset,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _touch_png(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_MAGIC)


def _fake_pages(workdir, specs):
    """specs: list of (zipnum, pdf_stem, n_pages) -> fake page PNGs under workdir/pages/gd1."""
    for zipnum, name, n_pages in specs:
        for i in range(1, n_pages + 1):
            _touch_png(workdir / "pages" / "gd1" / f"{zipnum:03d}_{name}_p{i}.png")


# --------------------------------------------------------------------------- #
# (a) manifest construction + nesting order + resumability bookkeeping
# --------------------------------------------------------------------------- #
def test_build_manifest_columns_and_docid_mapping(tmp_path):
    _fake_pages(tmp_path, [(0, "000001", 2), (1, "000042", 1)])
    df = build_manifest(tmp_path)

    assert list(df.columns) == [
        "doc_id", "subset", "image_path", "text_provided", "source_doc", "page_num",
    ]
    assert set(df["subset"]) == {"govdocs1"}
    assert len(df) == 3

    row = df[df["doc_id"] == "gd1/000_000001_p1"].iloc[0]
    assert row["image_path"] == "pages/gd1/000_000001_p1.png"
    assert row["source_doc"] == "gd1/000_000001"
    assert row["page_num"] == 1

    # multi-page doc: same source_doc, distinct page_num
    src2 = df[df["source_doc"] == "gd1/000_000001"]
    assert sorted(src2["page_num"].tolist()) == [1, 2]


def test_manifest_nesting_order_is_stable_and_deterministic(tmp_path):
    # a smaller pool, then grow it; shared docs keep their relative order (nested pools)
    _fake_pages(tmp_path, [(0, "aaa", 1), (2, "ccc", 1)])
    small = build_manifest(tmp_path)["doc_id"].tolist()

    _fake_pages(tmp_path, [(1, "bbb", 1)])
    big = build_manifest(tmp_path)["doc_id"].tolist()

    # deterministic: rows are sorted by image_path, and a rebuild is idempotent
    assert big == sorted(big)
    assert big == build_manifest(tmp_path)["doc_id"].tolist()
    # nesting: the earlier pool's docs are a subsequence of the grown pool, order preserved,
    # so "first N rows" of the big pool is a superset of the small pool (50k ⊂ 150k analogue)
    assert [d for d in big if d in set(small)] == small


def test_processed_zips_roundtrip_and_remaining(tmp_path):
    assert remaining_zips(tmp_path, 0, 5) == [0, 1, 2, 3, 4]
    assert read_processed_zips(tmp_path) == set()

    mark_zip_processed(tmp_path, 1)
    mark_zip_processed(tmp_path, 3)
    assert read_processed_zips(tmp_path) == {1, 3}
    assert remaining_zips(tmp_path, 0, 5) == [0, 2, 4]

    # duplicate marks don't corrupt the set or the remaining computation
    mark_zip_processed(tmp_path, 1)
    assert read_processed_zips(tmp_path) == {1, 3}
    assert remaining_zips(tmp_path, 0, 5) == [0, 2, 4]
    # ranges honour start/end bounds
    assert remaining_zips(tmp_path, 2, 4) == [2]


# --------------------------------------------------------------------------- #
# (b) dataset layout resolvable by load_corpus('r1_distractors')
# --------------------------------------------------------------------------- #
def test_load_corpus_against_generated_layout(tmp_path, monkeypatch):
    import bench.paths as bp

    monkeypatch.setattr(bp, "DATASETS_DIR", tmp_path / "datasets")
    from bench.schema import load_corpus, load_qrels, load_queries

    workdir = bp.dataset_dir("r1_distractors")
    assert workdir == tmp_path / "datasets" / "r1_distractors"
    workdir.mkdir(parents=True)
    _fake_pages(workdir, [(0, "000001", 2), (1, "000002", 1)])

    corpus_path, n = write_dataset(workdir)
    assert corpus_path == workdir / "corpus.parquet"
    assert n == 3

    corpus = load_corpus("r1_distractors")
    assert len(corpus) == 3
    assert {"doc_id", "image_path", "subset"} <= set(corpus.columns)
    # every image_path resolves under the dataset dir (the r1_embed_corpus payload contract)
    for rel in corpus["image_path"]:
        assert (workdir / rel).exists()

    # empty queries/qrels load without crashing (right columns, zero rows)
    assert len(load_queries("r1_distractors")) == 0
    assert len(load_qrels("r1_distractors")) == 0


# --------------------------------------------------------------------------- #
# optional end-to-end render (skipped without pdftoppm / reportlab)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="pdftoppm not installed")
def test_render_pdf_caps_pages_and_names_outputs(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")

    pdf = tmp_path / "doc.pdf"
    c = canvas.Canvas(str(pdf))
    for pg in range(3):  # 3-page PDF; render should cap at max_pages=2
        c.drawString(100, 700, f"page {pg}")
        c.showPage()
    c.save()

    out = tmp_path / "pages" / "gd1"
    imgs = render_pdf(pdf, out, "000_doc", dpi=72, max_pages=2)
    assert [p.name for p in imgs] == ["000_doc_p1.png", "000_doc_p2.png"]
    assert all(p.exists() and p.stat().st_size > 0 for p in imgs)


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="pdftoppm not installed")
def test_render_pdf_handles_corrupt_pdf_gracefully(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a real pdf")
    assert render_pdf(bad, tmp_path / "pages" / "gd1", "000_bad") == []

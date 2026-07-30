"""Unit tests for the pure mapping logic of the sujb preparer (no PDFs / npz needed)."""

import pytest

from bench.datasets import sujb


def test_parse_page_id_extracts_doc_and_1indexed_page():
    assert sujb.parse_page_id("Sb_2016_151_Castka_OZ_p045") == ("Sb_2016_151_Castka_OZ", 45)
    assert sujb.parse_page_id("BZ_VR1_p001") == ("BZ_VR1", 1)


def test_parse_page_id_rejects_malformed():
    with pytest.raises(ValueError):
        sujb.parse_page_id("BZ_VR1_page1")


def test_language_for_splits_standard_vs_paraphrase():
    assert sujb.language_for({"query_type": "standard"}) == "czech"
    assert sujb.language_for({"query_type": "paraphrase"}) == "czech_paraphrase"
    # explicit language field wins
    assert sujb.language_for({"query_type": "paraphrase", "language": "English"}) == "english"


def test_build_rows_drops_adversarial_and_namespaces_ids():
    page_ids = {"BZ_VR1_p001", "BZ_VR1_p002"}
    queries = [
        {"query_id": "std_0001", "query_text": "otázka", "query_type": "standard",
         "is_answerable": True, "relevant_page_ids": ["BZ_VR1_p001"]},
        {"query_id": "para_0001", "query_text": "varianta", "query_type": "paraphrase",
         "is_answerable": True, "relevant_page_ids": ["BZ_VR1_p001", "BZ_VR1_p002"]},
        {"query_id": "adv_0001", "query_text": "mimo rozsah", "query_type": "adversarial",
         "is_answerable": False, "relevant_page_ids": []},
    ]
    qrows, qrels = sujb.build_query_qrel_rows(queries, page_ids)

    # adversarial dropped -> 2 answerable query rows
    assert len(qrows) == 2
    assert {r["query_uid"] for r in qrows} == {"sujb/std_0001/czech", "sujb/para_0001/czech_paraphrase"}
    assert all(r["query_id"].startswith("sujb/") and r["subset"] == "sujb" for r in qrows)

    # 1 + 2 = 3 qrel rows, doc_ids namespaced, relevance binary
    assert len(qrels) == 3
    assert {r["doc_id"] for r in qrels} == {"sujb/BZ_VR1_p001", "sujb/BZ_VR1_p002"}
    assert all(r["relevance"] == 1 for r in qrels)


def test_build_rows_raises_on_unknown_relevant_page():
    with pytest.raises(ValueError, match="not in corpus"):
        sujb.build_query_qrel_rows(
            [{"query_id": "std_0001", "query_text": "q", "query_type": "standard",
              "is_answerable": True, "relevant_page_ids": ["NOPE_p999"]}],
            {"BZ_VR1_p001"},
        )

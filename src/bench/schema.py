"""Unified on-disk dataset schema shared by all benchmarks.

data/datasets/<name>/
    corpus.parquet   doc_id, subset, image_path (relative), text_provided, source_doc, page_num
    queries.parquet  query_uid, query_id, subset, language, text
    qrels.parquet    query_uid, doc_id, relevance
    docs.parquet     per-source-document metadata (file_name, license, ...), optional
    images/<subset>/...   page images
    pdfs/<subset>/...     original PDFs where the source dataset ships them

doc_id and query_id are namespaced with the subset ("<subset>/<local id>") so subsets can be
pooled into one corpus. query_uid additionally encodes the query language
("<subset>/<local id>/<language>") because translated variants share qrels.

OCR arm output (data/ocr/<dataset>/<engine>/<subset>.jsonl, one {"doc_id", "text"} per line)
is produced by `bench prepare-ocr` and joined onto the corpus at run time.
"""

import json

import pandas as pd

from bench.paths import dataset_dir, ocr_dir

CORPUS_COLUMNS = ["doc_id", "subset", "image_path", "text_provided", "source_doc", "page_num"]
QUERY_COLUMNS = ["query_uid", "query_id", "subset", "language", "text"]
QREL_COLUMNS = ["query_uid", "doc_id", "relevance"]


def load_corpus(dataset: str) -> pd.DataFrame:
    return pd.read_parquet(dataset_dir(dataset) / "corpus.parquet")


def load_queries(dataset: str, languages: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_parquet(dataset_dir(dataset) / "queries.parquet")
    if languages:
        df = df[df["language"].isin(languages)].reset_index(drop=True)
    return df


def load_qrels(dataset: str) -> pd.DataFrame:
    return pd.read_parquet(dataset_dir(dataset) / "qrels.parquet")


def save_unified(dataset: str, corpus: pd.DataFrame, queries: pd.DataFrame, qrels: pd.DataFrame) -> None:
    out = dataset_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)
    corpus[CORPUS_COLUMNS].to_parquet(out / "corpus.parquet", index=False)
    queries[QUERY_COLUMNS].to_parquet(out / "queries.parquet", index=False)
    qrels[QREL_COLUMNS].to_parquet(out / "qrels.parquet", index=False)


def load_ocr_texts(dataset: str, engine: str = "docling") -> dict[str, str]:
    """doc_id -> OCR text, merged across all subset shards."""
    texts: dict[str, str] = {}
    d = ocr_dir(dataset, engine)
    for shard in sorted(d.glob("*.jsonl")):
        with open(shard) as f:
            for line in f:
                rec = json.loads(line)
                texts[rec["doc_id"]] = rec["text"]
    return texts


def qrels_to_ranx_dict(qrels: pd.DataFrame) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for row in qrels.itertuples(index=False):
        out.setdefault(row.query_uid, {})[row.doc_id] = int(row.relevance)
    return out

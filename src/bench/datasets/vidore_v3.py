"""ViDoRe v3 (Illuin/NVIDIA, 2025) -> unified schema.

Each HF repo (vidore/vidore_v3_<subset>) has configs:
    corpus:             corpus_id, image, doc_id, markdown, page_number_in_doc
    queries:            query_id, query, language, ... (same query_id shared by 6 language variants)
    qrels:              query_id, corpus_id, score (graded: 1 partial, 2 full), per unique query
    documents_metadata: file_name, doc_id, url, doc_type, doc_language, license, ...
plus original PDFs under pdfs/<file_name> in the repo.
"""

import logging

import pandas as pd
from datasets import Image, load_dataset
from huggingface_hub import snapshot_download

from bench.paths import dataset_dir

log = logging.getLogger(__name__)

SUBSETS = [
    "finance_fr",
    "finance_en",
    "computer_science",
    "hr",
    "energy",
    "industrial",
    "pharmaceuticals",
    "physics",
]

DATASET_NAME = "vidore_v3"


def _ext_from_path(path: str | None) -> str:
    if path and "." in path:
        return path.rsplit(".", 1)[-1].lower()
    return "jpg"


def prepare() -> None:
    out = dataset_dir(DATASET_NAME)
    corpus_rows, query_rows, qrel_rows, doc_rows = [], [], [], []

    for subset in SUBSETS:
        hf_id = f"vidore/vidore_v3_{subset}"
        log.info("preparing %s", hf_id)

        # --- corpus: dump page images as files, keep provided markdown as the text-provided arm
        img_dir = out / "images" / subset
        img_dir.mkdir(parents=True, exist_ok=True)
        corpus = load_dataset(hf_id, "corpus", split="test").cast_column("image", Image(decode=False))
        for row in corpus:
            img = row["image"]
            ext = _ext_from_path(img.get("path"))
            img_path = img_dir / f"{row['corpus_id']}.{ext}"
            if not img_path.exists():
                img_path.write_bytes(img["bytes"])
            corpus_rows.append(
                {
                    "doc_id": f"{subset}/{row['corpus_id']}",
                    "subset": subset,
                    "image_path": str(img_path.relative_to(out)),
                    "text_provided": row["markdown"] or "",
                    "source_doc": str(row["doc_id"]),
                    "page_num": int(row["page_number_in_doc"]),
                }
            )

        # --- queries: one row per (query, language); language variants share query_id and qrels
        queries = load_dataset(hf_id, "queries", split="test").to_pandas()
        for row in queries.itertuples(index=False):
            query_rows.append(
                {
                    "query_uid": f"{subset}/{row.query_id}/{row.language}",
                    "query_id": f"{subset}/{row.query_id}",
                    "subset": subset,
                    "language": row.language,
                    "text": row.query,
                }
            )

        # --- qrels: query_id is unique per (query, language) row and qrels already cover
        # every language variant, so each qrel maps to exactly one query row
        qrels = load_dataset(hf_id, "qrels", split="test").to_pandas()
        qrels = qrels.drop_duplicates(subset=["query_id", "corpus_id"], keep="first")
        lang_of = dict(zip(queries["query_id"], queries["language"]))
        unknown = set(qrels["query_id"]) - set(lang_of)
        if unknown:
            raise RuntimeError(f"{subset}: {len(unknown)} qrel query_ids missing from queries")
        for row in qrels.itertuples(index=False):
            qrel_rows.append(
                {
                    "query_uid": f"{subset}/{row.query_id}/{lang_of[row.query_id]}",
                    "doc_id": f"{subset}/{row.corpus_id}",
                    "relevance": int(row.score),
                }
            )

        # --- per-document metadata (license bookkeeping) + original PDFs
        meta = load_dataset(hf_id, "documents_metadata", split="test").to_pandas()
        meta["subset"] = subset
        doc_rows.append(meta)

        pdf_snapshot = snapshot_download(hf_id, repo_type="dataset", allow_patterns=["pdfs/*"])
        pdf_link = out / "pdfs" / subset
        if not pdf_link.exists():
            pdf_link.parent.mkdir(parents=True, exist_ok=True)
            pdf_link.symlink_to(f"{pdf_snapshot}/pdfs")

    from bench.schema import save_unified

    save_unified(
        DATASET_NAME,
        pd.DataFrame(corpus_rows),
        pd.DataFrame(query_rows),
        pd.DataFrame(qrel_rows),
    )
    # doc_year & co. have mixed int/str types across subsets -> store all metadata as strings
    pd.concat(doc_rows, ignore_index=True).astype("string").to_parquet(out / "docs.parquet", index=False)
    log.info(
        "vidore_v3 ready: %d pages, %d query rows, %d qrels",
        len(corpus_rows),
        len(query_rows),
        len(qrel_rows),
    )

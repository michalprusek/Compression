"""MMDocIR evaluation set (Apache-2.0) -> unified schema.

Repo files used:
    MMDocIR_annotations.jsonl  one record per document: doc_name, domain,
                               questions: [{Q, A, page_id: [int], type, ...}]
    MMDocIR_pages.parquet      page-level records incl. image_binary (exact columns vary;
                               handled dynamically)
    MMDocIR_layouts.parquet    layout-level records: doc_name, page_id, layout_id, type,
                               text, ocr_text, vlm_text  -> used to build provided page text
    doc_miscellaneous/doc_pdfs.rar  original PDFs (used by prepare-ocr, needs 7z/unrar)

Queries are English-only. Subset column = document domain (incl. Law, Government).
"""

import json
import logging

import pandas as pd
from huggingface_hub import hf_hub_download

from bench.paths import dataset_dir

log = logging.getLogger(__name__)

HF_ID = "MMDocIR/MMDocIR_Evaluation_Dataset"
DATASET_NAME = "mmdocir"


def _page_text_from_layouts(layouts: pd.DataFrame) -> dict[tuple[str, int], str]:
    """Concatenate layout texts into page-level provided text (their OCR/VLM extraction)."""
    parts: dict[tuple[str, int], list[str]] = {}
    cols = layouts.columns
    for row in layouts.sort_values(["doc_name", "page_id", "layout_id"]).itertuples(index=False):
        text = ""
        for col in ("text", "ocr_text", "vlm_text"):
            if col in cols:
                val = getattr(row, col)
                if isinstance(val, str) and val.strip():
                    text = val.strip()
                    break
        if text:
            parts.setdefault((row.doc_name, int(row.page_id)), []).append(text)
    return {k: "\n".join(v) for k, v in parts.items()}


def prepare() -> None:
    out = dataset_dir(DATASET_NAME)
    img_dir = out / "images" / "pages"
    img_dir.mkdir(parents=True, exist_ok=True)

    pages_path = hf_hub_download(HF_ID, "MMDocIR_pages.parquet", repo_type="dataset")
    layouts_path = hf_hub_download(HF_ID, "MMDocIR_layouts.parquet", repo_type="dataset")
    ann_path = hf_hub_download(HF_ID, "MMDocIR_annotations.jsonl", repo_type="dataset")

    layouts = pd.read_parquet(layouts_path)
    page_text = _page_text_from_layouts(layouts)

    pages = pd.read_parquet(pages_path)
    log.info("pages.parquet columns: %s", list(pages.columns))
    doc_domain: dict[str, str] = {}
    corpus_rows = []
    for row in pages.itertuples(index=False):
        doc_name = row.doc_name
        page_id = int(row.page_id)
        if "domain" in pages.columns:
            doc_domain.setdefault(doc_name, row.domain)
        img_path = img_dir / f"{doc_name}__p{page_id}.jpg"
        if not img_path.exists():
            img_path.write_bytes(row.image_binary)
        # prefer page-level provided text if the parquet has it, else aggregate layouts
        provided = ""
        for col in ("ocr_text", "vlm_text", "text"):
            if col in pages.columns:
                val = getattr(row, col)
                if isinstance(val, str) and val.strip():
                    provided = val.strip()
                    break
        if not provided:
            provided = page_text.get((doc_name, page_id), "")
        corpus_rows.append(
            {
                "doc_id": f"{doc_name}/p{page_id}",
                "subset": doc_domain.get(doc_name, "unknown"),
                "image_path": str(img_path.relative_to(out)),
                "text_provided": provided,
                "source_doc": doc_name,
                "page_num": page_id,
            }
        )

    query_rows, qrel_rows = [], []
    with open(ann_path) as f:
        for line in f:
            rec = json.loads(line)
            doc_name = rec["doc_name"]
            subset = doc_domain.get(doc_name, rec.get("domain", "unknown"))
            for qi, q in enumerate(rec["questions"]):
                query_uid = f"{doc_name}/q{qi}/english"
                query_rows.append(
                    {
                        "query_uid": query_uid,
                        "query_id": f"{doc_name}/q{qi}",
                        "subset": subset,
                        "language": "english",
                        "text": q["Q"],
                    }
                )
                for page in q["page_id"]:
                    qrel_rows.append(
                        {"query_uid": query_uid, "doc_id": f"{doc_name}/p{int(page)}", "relevance": 1}
                    )

    from bench.schema import save_unified

    corpus = pd.DataFrame(corpus_rows)
    qrels = pd.DataFrame(qrel_rows)
    missing = set(qrels["doc_id"]) - set(corpus["doc_id"])
    if missing:
        log.warning("%d qrel doc_ids missing from corpus, e.g. %s", len(missing), sorted(missing)[:5])
    save_unified(DATASET_NAME, corpus, pd.DataFrame(query_rows), qrels)
    log.info("mmdocir ready: %d pages, %d queries, %d qrels", len(corpus), len(query_rows), len(qrels))

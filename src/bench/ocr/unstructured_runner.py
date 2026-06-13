"""Unstructured text-extraction arm.

partition_pdf splits a document into elements, each carrying metadata.page_number;
we group elements per page and serialize to markdown-ish text (tables as HTML when
infer_table_structure is on, which Unstructured emits in metadata.text_as_html).

Output: data/ocr/<dataset>/<engine>/<shard>.jsonl with {"doc_id", "text"} per line,
resumable. The engine name encodes the config variant (e.g. "unstructured-hires").

Runs in a dedicated venv (UNSTRUCTURED_BIN env not needed — imported directly when this
module runs inside the unstructured venv via `bench prepare-ocr --engine unstructured`).
"""

import json
import logging
from collections import defaultdict
from pathlib import Path

import pandas as pd

from bench.paths import dataset_dir, ocr_dir
from bench.schema import load_corpus

log = logging.getLogger(__name__)


def _elements_to_pages(elements, engine_label: str) -> dict[int, str]:
    """Group Unstructured elements by page_number -> markdown-ish text."""
    pages: dict[int, list[str]] = defaultdict(list)
    for el in elements:
        page = getattr(el.metadata, "page_number", None) or 1
        category = el.category if hasattr(el, "category") else type(el).__name__
        if category == "Table":
            html = getattr(el.metadata, "text_as_html", None)
            pages[page].append(html or el.text)
        elif category == "Title":
            pages[page].append(f"# {el.text}")
        else:
            pages[page].append(el.text)
    return {p: "\n\n".join(s for s in segs if s and s.strip()) for p, segs in pages.items()}


def run_ocr(
    dataset: str,
    mode: str = "pdf",
    shard: int = 0,
    n_shards: int = 1,
    page_num_base: int = 0,
    strategy: str = "hi_res",
    engine_label: str = "unstructured",
    infer_table_structure: bool = True,
    hi_res_model_name: str | None = None,
) -> None:
    if mode != "pdf":
        raise ValueError("unstructured engine only supports mode=pdf")
    from unstructured.partition.pdf import partition_pdf

    corpus = load_corpus(dataset)
    ds_dir = dataset_dir(dataset)
    out_dir = ocr_dir(dataset, engine_label)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"shard_{shard:02d}_of_{n_shards:02d}.jsonl"

    done: set[str] = set()
    for f in out_dir.glob("*.jsonl"):
        with open(f) as fh:
            done.update(json.loads(line)["doc_id"] for line in fh)

    docs = pd.read_parquet(ds_dir / "docs.parquet")
    docs = docs[[i % n_shards == shard for i in range(len(docs))]]
    corpus_by_doc = dict(tuple(corpus.groupby("source_doc")))

    n_written = n_missing = 0
    with open(out_file, "a") as out:
        for row in docs.itertuples(index=False):
            doc_id = str(row.doc_id)
            pages_corpus = corpus_by_doc.get(doc_id)
            if pages_corpus is None or all(d in done for d in pages_corpus["doc_id"]):
                continue
            pdf_path = ds_dir / "pdfs" / row.subset / row.file_name
            if not pdf_path.exists():
                log.warning("missing PDF for %s", doc_id)
                continue
            try:
                kwargs = dict(
                    filename=str(pdf_path),
                    strategy=strategy,
                    infer_table_structure=infer_table_structure,
                )
                if hi_res_model_name:
                    kwargs["hi_res_model_name"] = hi_res_model_name
                elements = partition_pdf(**kwargs)
                page_text = _elements_to_pages(elements, engine_label)
            except Exception as e:  # noqa: BLE001 - one bad doc must not kill the run
                log.error("unstructured failed for %s: %s", doc_id, e)
                page_text = {}
            for prow in pages_corpus.itertuples(index=False):
                if prow.doc_id in done:
                    continue
                page_idx = int(prow.page_num) + (1 - page_num_base)  # unstructured is 1-based
                text = page_text.get(page_idx, "")
                if not text:
                    n_missing += 1
                out.write(json.dumps({"doc_id": prow.doc_id, "text": text}) + "\n")
                n_written += 1
            out.flush()
    log.info("unstructured shard done: %d pages, %d empty/missing", n_written, n_missing)

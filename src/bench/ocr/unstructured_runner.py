"""Unstructured text-extraction arm (per-page, like the docling runner).

Each corpus page is extracted as a standalone single-page PDF through partition_pdf,
so giant source documents (ViDoRe v3 has a 597-page PDF) don't block the run and the
granularity matches the page-level retrieval task. Tables are emitted as HTML when
infer_table_structure is on (metadata.text_as_html).

Output: data/ocr/<dataset>/<engine-variant>/<shard>.jsonl with {"doc_id", "text"} per line,
resumable. Runs inside a dedicated unstructured venv.
"""

import io
import json
import logging
import os
from pathlib import Path

import pandas as pd

from bench.paths import dataset_dir, ocr_dir
from bench.schema import load_corpus

log = logging.getLogger(__name__)


def _page_pdf_bytes(pdf_path: Path, page_num_1based: int) -> bytes:
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(str(pdf_path))
    writer = PdfWriter()
    writer.add_page(reader.pages[page_num_1based - 1])
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _elements_to_text(elements) -> str:
    parts = []
    for el in elements:
        category = getattr(el, "category", type(el).__name__)
        if category == "Table":
            html = getattr(el.metadata, "text_as_html", None)
            parts.append(html or el.text)
        elif category == "Title":
            parts.append(f"# {el.text}")
        else:
            parts.append(el.text)
    return "\n\n".join(p for p in parts if p and p.strip())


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
    # optional subset restriction (BENCH_SUBSETS=finance_en,hr) — unstructured hi_res is too
    # slow for the full corpus, so the parser comparison is run on a table-heavy subset
    subset_filter = os.environ.get("BENCH_SUBSETS")
    if subset_filter:
        keep = {s.strip() for s in subset_filter.split(",")}
        corpus = corpus[corpus["subset"].isin(keep)].reset_index(drop=True)
        log.info("restricted to subsets %s: %d pages", keep, len(corpus))
    ds_dir = dataset_dir(dataset)
    out_dir = ocr_dir(dataset, engine_label)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"shard_{shard:02d}_of_{n_shards:02d}.jsonl"

    done: set[str] = set()
    for f in out_dir.glob("*.jsonl"):
        with open(f) as fh:
            done.update(json.loads(line)["doc_id"] for line in fh)

    docs = pd.read_parquet(ds_dir / "docs.parquet")
    pdf_map = {
        str(r.doc_id): ds_dir / "pdfs" / r.subset / r.file_name
        for r in docs.itertuples(index=False)
        if (ds_dir / "pdfs" / r.subset / r.file_name).exists()
    }

    todo = [
        row
        for i, row in enumerate(corpus.itertuples(index=False))
        if i % n_shards == shard and row.doc_id not in done
    ]
    log.info("unstructured %s shard %d/%d: %d pages to do (%d done)",
             engine_label, shard, n_shards, len(todo), len(done))

    kwargs = dict(strategy=strategy, infer_table_structure=infer_table_structure)
    if hi_res_model_name:
        kwargs["hi_res_model_name"] = hi_res_model_name

    n_err = n_empty = 0
    with open(out_file, "a") as out:
        for j, row in enumerate(todo):
            pdf_path = pdf_map.get(row.source_doc)
            try:
                if pdf_path is None:
                    raise FileNotFoundError(f"no PDF for {row.source_doc}")
                one_based = int(row.page_num) + (1 - page_num_base)
                payload = _page_pdf_bytes(pdf_path, one_based)
                elements = partition_pdf(file=io.BytesIO(payload), **kwargs)
                text = _elements_to_text(elements)
            except Exception as e:  # noqa: BLE001 - one bad page must not kill the run
                n_err += 1
                log.error("unstructured failed for %s: %s", row.doc_id, e)
                text = ""
            if not text:
                n_empty += 1
            out.write(json.dumps({"doc_id": row.doc_id, "text": text}) + "\n")
            out.flush()
            if (j + 1) % 100 == 0:
                log.info("progress: %d/%d (errors %d, empty %d)", j + 1, len(todo), n_err, n_empty)
    log.info("unstructured shard done: %d pages, %d errors, %d empty", len(todo), n_err, n_empty)
